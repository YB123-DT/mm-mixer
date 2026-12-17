from pathlib import Path
import sys,json,torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
root=Path.cwd().parent

def gram_loss(h,mask,target):
    x=F.normalize(h,dim=-1)
    valid=(mask.unsqueeze(-1)&mask.unsqueeze(-2)).tril(-1)
    return ((x@x.transpose(1,2)-target).square()*valid).sum()/valid.sum().clamp_min(1)

def check():
    h=torch.randn(2,4,768,requires_grad=True)
    v=torch.tensor([[True,True,False,False],[True,False,False,False]])
    target=torch.zeros(2,4,4)
    loss=gram_loss(h,v,target)
    torch.testing.assert_close(loss,F.cosine_similarity(h[0,:1],h[0,1:2]).square().sum())
    loss.backward()
    assert h.grad.isfinite().all() and h.grad.abs().sum()>0 and not h.grad[~v].any()
    assert gram_loss(h,v&False,target)==0

def fit(ds,seed):
    H,P=torch.load(root/f'{ds}_train.pt',weights_only=True)
    def prepare(target):
        p=torch.cat([v.mean(0) if ds=='f4' else v[0] for v in target.values()])
        torch.testing.assert_close(p,P.mean(0),rtol=0,atol=3e-6)
        lens=[v.shape[1] if ds=='f4' else len(v[0]) for v in target.values()]
        return {k:(h@h.transpose(1,2)).mean(0) for k,h in zip(target,H.split(lens,1))}
    stash={}
    def attach(net):
        def capture(m,x):
            if m.training:stash['h']=x[0]
        net.classifier.register_forward_pre_hook(capture)
        return net
    def extra(mask):
        target=pad_sequence([F.pad(bank[k],(0,mask.size(1)-len(bank[k]))) for k in stash.pop('keys')],batch_first=True)
        return gram_loss(stash.pop('h'),mask,target.to(mask.device))
    if ds=='f4':
        from experiments.o2_m3ed import run
        cfg=json.loads((root.parent/'O2_M3ED_20261213/f4/config.json').read_text())
        raw=Path('/data2/yb/datasets/M3ED/official')
        data=run.load(raw,raw/cfg['pickle'])
        target=torch.load(root.parent/'O2_M3E_20261214/f4.pt',weights_only=True,map_location='cpu')
        assert list(target)==list(data['train'])
        bank=prepare(target)
        original,old=run.O2,run.batches
        def batches(*args,**kwargs):
            for keys,b in old(*args,**kwargs):
                stash['keys']=keys
                yield keys,b
        run.batches=batches
        run.O2=lambda *a:attach(original(*a))
        run.mixed_kd=lambda z,y,q,mask,weight:run.pure_kd(z,q,mask)+extra(mask)
        run.fit(data,target,seed,'cuda',50,Path('.'))
    else:
        import kd
        bank=prepare(torch.load(ds+'.pt',map_location='cpu',weights_only=False))
        original=kd.train.build_model
        def build(config):
            net=attach(original(config))
            def capture(m,x):
                if m.training:stash['keys']=x[0]['dialogue_ids']
            net.register_forward_pre_hook(capture)
            return net
        def criterion(output,labels,auxiliary_weight,class_weights=None):
            mask,q=output['target']
            z=output['logits'][mask]
            return {'loss':F.kl_div(z.log_softmax(-1),q,reduction='batchmean')+extra(mask)}
        kd.train.build_model=build
        kd.distill=criterion
        kd.ALPHA=1.
        kd.run('train',ds,seed)

if __name__=='__main__':
    check()
    if len(sys.argv)>1:fit(sys.argv[1],int(sys.argv[2]))
