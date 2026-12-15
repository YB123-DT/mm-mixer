"""Three-modality MSCR for the two existing causal O2 training paths."""
import argparse
import math
import hashlib
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from zkd import ROOT, BASE, IE, TV, digest, read, write

PARAMS = dict(dom=.05, syn=.03, margin=.04, sharpness=10., gate_scale=5., threshold=1.2)


# Group -> (MSCR reaches projections, dominance coefficient)
PROJECTION = {'M5': (True, .05), 'M6': (False, .50), 'M7': (True, .50), 'M8': (True, 1.),
              'M7_light': (True, .25), 'M4_nodetach': (True, 1.)}


def settings(group):
    connected, dom = PROJECTION.get(group, (False, PARAMS['dom']))
    return dict(PARAMS, dom=dom, connected=connected)


def permute(h, active, m, generator):
    out = h.clone()
    indices = active[...,m].nonzero()
    n = len(indices)
    if n > 1:
        i,j = indices[torch.randperm(n,device=h.device,generator=generator)].T
        out[i,j,m] = h[i.roll(1),j.roll(1),m]
    return out


def js(logp,logq):
    mid = torch.logaddexp(logp,logq) - 0.6931471805599453
    return .5*((logp.exp()*(logp-mid)).sum(-1)+(logq.exp()*(logq-mid)).sum(-1))


def gate_weight(group, best, sensitivities, active):
    if group in ('M4', 'M4_nodetach'):
        # Natural-log JS lies in [0, log(2)]. Ignore absent streams.
        js_values = sensitivities.detach()
        high = js_values.masked_fill(~active, -torch.inf).amax(-1)
        low = js_values.masked_fill(~active, torch.inf).amin(-1)
        return ((high - low) / math.log(2)).clamp(0, 1)
    if group == 'M3' or group in PROJECTION:
        return torch.ones_like(best)
    return torch.sigmoid(PARAMS['gate_scale']*(best-PARAMS['threshold']))


def dominance(sensitivities, active, sharpness, selected=None):
    if selected is None:
        return (sharpness*sensitivities.masked_fill(~active,-torch.inf)).logsumexp(-1)/sharpness
    eligible = active & selected
    # Avoid an all-minus-infinity softmax backward when no modality qualifies.
    any_selected = eligible.any(-1)
    logits = (sharpness*sensitivities).masked_fill(~eligible,-torch.inf)
    logits = torch.where(any_selected[:,None],logits,0.)
    return torch.where(any_selected,logits.logsumexp(-1)/sharpness,0.)


class Regularizer:
    def __init__(self,seed,steps,group="M1"):
        self.group = group
        self.params = settings(group)
        self.steps = steps
        self.rng = torch.Generator(device='cuda').manual_seed(seed+671)
        self.batch = None
        self.stats = []
        self.dom_mask = None
        self.epoch = 0
        self.probes = None

    def attach(self, net):
        self.net = net
        def capture(block,inputs):
            if block.training:
                h, active, speakers = inputs[:3]
                self.batch = (h if self.params['connected'] else h.detach(),
                              active.detach(), speakers.detach())
        net.blocks[0].register_forward_pre_hook(capture)
        return net

    def __call__(self, labels, valid):
        h,active,speakers = self.batch
        self.batch = None
        active = active.bool() & valid.bool().unsqueeze(-1)
        h = h * active.unsqueeze(-1)
        keep = active.sum(-1)>=2
        y = labels[keep]
        a = active[keep]
        if self.probes is None:
            with torch.random.fork_rng(devices=[0]):
                self.probes = nn.ModuleList([nn.Linear(h.size(-1),self.net.classifier.out_features)
                                             for _ in range(3)]).cuda()
            self.opt = torch.optim.AdamW(self.probes.parameters(),lr=.001,weight_decay=.0001)
        # Separate online probes. No probe gradient enters the O2 input projections.
        uni = torch.stack([head(h[:,:,m].detach()) for m,head in enumerate(self.probes)],2)
        prob = uni.detach()[keep].softmax(-1).gather(-1,y[:,None,None].expand(-1,3,1)).squeeze(-1)
        self.opt.zero_grad(set_to_none=True)
        F.cross_entropy(uni[active],labels.unsqueeze(-1).expand_as(active)[active]).backward()
        self.opt.step()
        prob = prob.masked_fill(~a,0.)
        best = -prob.max(-1).values.clamp_min(1e-12).log()
        ref = -(prob.sum(-1)/a.sum(-1)).clamp_min(1e-12).log()

        def fuse(x):
            for block in self.net.blocks:
                if hasattr(self.net,'config'):
                    x,_ = block(x,active,speakers,None)
                else:
                    x = block(x,active,speakers)
            return self.net.classifier(x[keep].flatten(1)).log_softmax(-1)

        # Match all four views without independent stochastic dropout noise.
        self.net.blocks.eval()
        try:
            p = fuse(h)
            sensitivities = torch.stack([js(p,fuse(permute(h,active,m,self.rng)))
                                         for m in range(3)],-1)
        finally:
            self.net.blocks.train()
        t = PARAMS['sharpness']
        dom = dominance(sensitivities,a,t,self.dom_mask)
        syn = (PARAMS['margin']+F.nll_loss(p,y,reduction='none')-ref).relu()
        gate = gate_weight(self.group,best,sensitivities,a)
        reg = gate*(self.params['dom']*dom+PARAMS['syn']*syn)
        self.stats.append(torch.cat([(sensitivities.detach()*a).sum(0),a.sum(0),
                          torch.stack([gate.sum(),dom.detach().sum(),syn.detach().sum(),
                                       reg.detach().sum(),keep.sum()])]))
        if len(self.stats)==self.steps:
            self.epoch += 1
            s=torch.stack(self.stats).sum(0)
            self.stats.clear()
            vals=torch.cat([s[:3]/s[3:6].clamp_min(1),s[6:10]/s[-1].clamp_min(1)])
            assert vals.isfinite().all()
            with open('sensitivity.csv','a') as f:
                if self.epoch==1:
                    print('epoch,js_t,js_a,js_v,gate,dom,syn,penalty',file=f)
                print(self.epoch,*vals.tolist(),sep=',',file=f)
        return reg.sum()/max(1,len(y))


def train(ds,group,seed):
    folder=ROOT/f'{ds}_{group}_{seed}'
    folder.mkdir()
    os.chdir(folder)
    kd_mode = group=='M2'
    meta=dict(ds=ds,group=group,seed=seed,source=digest(Path(__file__)),params=settings(group),
              torch=str(torch.__version__),cuda=torch.version.cuda,uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    if ds in ('iemocap','meld'):
        archive=BASE/'O2_KDHigh_20261213'/ds
        sys.path[:0]=[str(archive/'code'),str(archive)]
        import kd
        for name in ('base','code','source_commit.txt'):
            Path(name).symlink_to(archive/name)
        cfg=kd.setup(ds,seed)
        steps=math.ceil(len(cfg["train_dialogue_ids"])/cfg["training"]["batch_size"])
        reg=Regularizer(seed,steps,group)
        build=kd.train.build_model
        kd.train.build_model=lambda config: reg.attach(build(config))
        def criterion(output,labels,auxiliary_weight,class_weights=None):
            assert class_weights is None
            mask=output['umask'].bool()
            z=output['logits'][mask]
            base=(F.kl_div(z.log_softmax(-1),output['target'][1],reduction='batchmean')
                  if kd_mode else F.cross_entropy(z,labels[mask]))
            return {'loss':base+reg(labels,mask)}
        if kd_mode:
            assert ds=="iemocap"
            for ext in ('pt','json'):
                name='iemocap.'+ext
                Path(name).symlink_to(IE/'T1_A1'/name)
            meta['cache']=digest(Path('iemocap.pt'))
            write('job.json',meta)
            kd.ALPHA=1.
            kd.distill=criterion
            kd.run('train',ds,seed)
        else:
            write('job.json',meta)
            kd.train.dialogue_loss=criterion
            args=dict(cfg['training'],output=str(folder/f'runs/{ds}_O2_seed{seed}'))
            kd.train.run_training(argparse.Namespace(**args),kd.train.MixerConfig(**cfg['model']))
        assert reg.epoch==cfg["training"]["epochs"]
        kd.run('verify',ds,seed)
        best=read(Path(f'runs/{ds}_O2_seed{seed}/best_test_metrics.json'))
        result=dict(epoch=best['epoch'],peak=100*best['weighted_f1'])
    else:
        from experiments.o2_m3ed import run
        cfg=read(BASE/f'O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_{seed}/config.json')
        raw=Path('/data2/yb/datasets/M3ED/official')
        assert digest(raw/cfg['pickle'])==cfg['sha256']
        data=run.load(raw,raw/cfg['pickle'])
        bank=None
        if kd_mode:
            bank=torch.load(TV/f'{ds}.pt',weights_only=True)
            assert list(bank)==list(data['train'])
            q=torch.cat(list(bank.values()),1)
            assert q.shape==(3,17427,7)
            meta['cache']=hashlib.sha256(q.numpy().tobytes()).hexdigest()
            assert meta['cache']==cfg['target_sha256']
        write('baseline_config.json',cfg)
        write('job.json',meta)
        reg=Regularizer(seed,(len(data['train'])+31)//32,group)
        curve=[]
        def record(net,epoch):
            assert reg.epoch==epoch
            val=run.score(net,data['test'],'cuda')['wf1']
            if not curve or val>max(curve):
                torch.save(net.state_dict(),'peak.pt')
            curve.append(val)
            write('curve.json',curve)
        net=run.fit(data,bank,seed,'cuda',cfg['epochs'],folder,lr=cfg['lr'],
                    dropout=cfg['dropout'],batch_size=cfg['batch_size'],epoch_hook=record,regularizer=reg)
        net.load_state_dict(torch.load('peak.pt',map_location='cuda',weights_only=True))
        assert run.score(net,data['test'],'cuda')['wf1']==max(curve)
        result=dict(epoch=curve.index(max(curve))+1,peak=max(curve),val_selected=read(Path('metrics.json'))['test']['wf1'])
    write('verified.json',result)
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    ds,group,seed=sys.argv[1:]
    assert ds in ('iemocap','meld','f1','f4') and group in ('M1','M2','M3','M4',*PROJECTION) and int(seed) in (0,1,42)
    train(ds,group,int(seed))
