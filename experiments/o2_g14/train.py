import hashlib,json,random,sys,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def supcon(x,y):
    scores=x@x.T/.1
    eye=torch.eye(len(y),dtype=torch.bool,device=y.device)
    pos=(y[:,None]==y[None,:])&~eye
    n=pos.sum(1)
    lp=scores.masked_fill(eye,-1e9).log_softmax(1)
    return -(lp.masked_fill(~pos,0).sum(1)/n.clamp_min(1)).sum()/(n>0).sum().clamp_min(1)

class Objective(nn.Module):
    def __init__(self,mode,c,seed):
        super().__init__()
        self.mode=mode
        self.rng=np.random.default_rng(seed+100)
        with torch.random.fork_rng(devices=[]):
            if mode in ('G1','G2'):
                self.proj=nn.Linear(768,128)
            if mode=='G2':
                self.proto=nn.Parameter(F.normalize(torch.randn(c,128),dim=1))
    def forward(self,h,z,y,q,head):
        if self.mode=='G4':
            perm=torch.as_tensor(self.rng.permutation(len(y)),device=y.device)
            a=h.new_tensor(self.rng.beta(.2,.2,(len(y),1)))
            z=head(a*h+(1-a)*h[perm])
            q=a*q+(1-a)*q[perm]
        loss=F.kl_div(z.log_softmax(-1),q,reduction='batchmean')
        if self.mode in ('G1','G2'):
            x=F.normalize(self.proj(h),dim=1)
            aux=supcon(x,y) if self.mode=='G1' else F.cross_entropy(x@F.normalize(self.proto,dim=1).T/.1,y)
            loss=loss+.05*aux
        return loss

def step(closure,opt,params,sam):
    opt.zero_grad(set_to_none=True)
    if sam:rng=torch.cuda.get_rng_state()
    loss=closure()
    loss.backward()
    if sam:
        with torch.no_grad():
            pairs=[(p,p.detach().clone()) for p in params if p.grad is not None]
            norm=torch.linalg.vector_norm(torch.stack([p.grad.norm() for p,_ in pairs]))
            for p,_ in pairs:p.add_(p.grad*(.05/norm.clamp_min(1e-12)))
        opt.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        try:closure().backward()
        finally:
            with torch.no_grad():
                for p,w in pairs:p.copy_(w)
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()

def main(ds,mode,seed):
    assert mode in ('G0','G1','G2','G3','G4')
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    torch.set_num_threads(1)
    f4=ds=='f4'
    if f4:
        from experiments.o2_m3ed import run
        cfg=read(BASE/'O2_M3ED_20261213/f4/config.json')
        raw=Path('/data2/yb/datasets/M3ED/official')
        assert digest(raw/cfg['pickle'])==cfg['sha256']
        data=run.load(raw,raw/cfg['pickle'])
        cache=BASE/'O2_M3E_20261214/f4.pt'
        bank=torch.load(cache,map_location='cpu',weights_only=True)
        assert list(bank)==list(data['train'])
        assert hashlib.sha256(torch.cat(list(bank.values()),1).numpy().tobytes()).hexdigest()==read(BASE/'O2_M3ED_F4Peak_20261214/peak1.0_0/config.json')['target_sha256']
        bank={k:v.mean(0) for k,v in bank.items()}
        net=run.O2('m3ed').cuda()
        def batches():
            for keys,b in run.batches(data['train'],'cuda',True):yield keys,b,b['y']
        def evaluate(split):
            m=run.score(net,data[split],'cuda')
            return dict(wf1=m['wf1'],macro=float(np.mean(m['class_f1'])),classes=m['class_f1'])
        args=cfg
    else:
        import kd
        tr=kd.train
        cfg=kd.setup(ds,seed)
        args=cfg['training']
        cache=Path(ds+'.pt')
        assert digest(cache)==read(Path(ds+'.json'))['cache']
        targets=torch.load(cache,weights_only=False,map_location='cpu')
        assert list(targets)==cfg['train_dialogue_ids']
        bank={k:v[0] for k,v in targets.items()}
        train=tr.CSSDialogueDataset(args['pickle'],ds,'train',dialogue_ids=args['train_ids'])
        loader=tr.DataLoader(train,batch_size=32,shuffle=True,collate_fn=tr.collate_dialogues)
        test=kd.loader(cfg,'test')
        net=tr.build_model(tr.MixerConfig(**cfg['model'])).cuda()
        def batches():
            for b in loader:
                keys=b['dialogue_ids']
                assert torch.equal(torch.cat([targets[k][1] for k in keys]),b['labels'][b['umask']])
                b=tr.move_batch(b,'cuda')
                yield keys,b,b['labels']
        def evaluate(split):
            m=tr.evaluate(net,test,'cuda')
            return dict(wf1=100*m['weighted_f1'],macro=100*m['macro_f1'],classes=[100*x for x in m['class_f1']])
    meta=dict(source=cfg,seed=seed,mode=mode,ds=ds,cache=digest(cache),gpu=os.environ['CUDA_VISIBLE_DEVICES'],script=digest(Path(__file__)),aux=.05,tau=.1,dim=128,rho=.05,alpha=.2)
    Path('config.json').write_text(json.dumps(meta))
    obj=Objective(mode,net.classifier.out_features,seed).cuda()
    params=list(net.parameters())+list(obj.parameters())
    opt=torch.optim.AdamW(params,lr=args['lr'],weight_decay=args['wd' if f4 else 'weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args['epochs'])
    stash=[]
    def capture(m,x):
        if m.training:stash.append(x[0])
    net.classifier.register_forward_pre_hook(capture)
    best=-1
    for epoch in range(1,args['epochs']+1):
        net.train()
        total=torch.zeros((),device='cuda')
        for keys,b,y in batches():
            mask=b['umask'].bool()
            q=torch.cat([bank[k] for k in keys]).cuda()
            def closure():
                out=net(b)
                z=out if f4 else out['logits']
                h=stash.pop()[mask]
                # Functional call avoids invoking the classifier capture hook twice.
                return obj(h,z[mask],y[mask],q,lambda x:F.linear(x,net.classifier.weight,net.classifier.bias))
            total+=step(closure,opt,params,mode=='G3')
        assert not stash and torch.isfinite(total)
        net.eval()
        m=evaluate('val' if f4 else 'test')
        sched.step()
        print(json.dumps(dict(epoch=epoch,total=total.item(),**m)),flush=True)
        if m['wf1']>best:
            best=m['wf1'];selected=epoch
            torch.save(net.state_dict(),'best.pt')
    net.load_state_dict(torch.load('best.pt',weights_only=True))
    assert evaluate('val' if f4 else 'test')['wf1']==best
    Path('result.json').write_text(json.dumps(dict(epoch=selected,selection=best,**evaluate('test'))))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
