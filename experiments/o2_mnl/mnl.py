"""Pairwise MNL with shared causal, modality-isolated auxiliary paths."""
import argparse
import os
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from zkd import ROOT, BASE, read, write, digest


def components(z, fused, y, active):
    # valid utterances only. Edges indexed by [utterance, source, receiver].
    logp=z.log_softmax(-1)
    p=logp.detach().exp()
    target=F.one_hot(y,z.size(-1)).bool()
    rival=fused.detach().masked_fill(target,-torch.inf).argmax(-1)
    def at(values,labels):
        return values.gather(2,labels[:,None,None].expand(-1,3,1)).squeeze(-1)
    true_p=at(p,y)
    margin=at(z.detach(),y)-at(z.detach(),rival)
    def higher(x):
        return x[:,:,None]>x[:,None,:]
    edges=active[:,:,None] & active[:,None,:] & higher(true_p) & higher(margin)
    ce=-at(logp,y)
    aux=((ce*active).sum(0)/active.sum(0).clamp_min(1)).sum()
    # Average over physically present unordered pairs, including abstentions.
    n=active.sum(1)
    scale=edges.float()/((n*(n-1)/2).clamp_min(1)[:,None,None])
    non_target=p.masked_fill(target[:,None,:],0.)
    terms=-(non_target @ logp.transpose(1,2))
    extra=(scale*ce[:,None,:]).sum()/logp.numel()*3
    neg=(scale*terms).sum()/logp.numel()*3
    return aux,extra,neg,edges


class Context:
    def __init__(self,group):
        self.group=group
        self.collect=False
        self.records=[]
        self.stats=[]

    def attach(self,net):
        self.net=net
        with torch.random.fork_rng(devices=[]):
            net.context_heads=nn.ModuleList([nn.Linear(256,net.classifier.out_features)
                                            for _ in range(3)]).to(net.classifier.weight.device)
        def capture(block,inputs):
            if block.training or self.collect:
                self.inputs=inputs[:3]
        def output(module,inputs,out):
            if module.training or self.collect:
                self.fused=out['logits'] if isinstance(out,dict) else out
            if self.collect:
                b=inputs[0]
                z,a=self.context()
                y=b['labels'] if 'labels' in b else b['y']
                self.records.append((z.argmax(-1).cpu(),a.cpu(),y.cpu()))
        net.blocks[0].register_forward_pre_hook(capture)
        net.register_forward_hook(output)
        return net

    def context(self):
        h,a,speakers=self.inputs
        for block in self.net.blocks:
            h=block.temporal(h,a,speakers)
            update=block.ffn(block.norm(h))
            h=(h+update)*a[...,None]
        z=torch.stack([head(h[:,:,m]) for m,head in enumerate(self.net.context_heads)],2)
        return z,a.bool()

    def __call__(self,labels,mask):
        z,a=self.context()
        aux,extra,neg,edges=components(z[mask],self.fused[mask],labels[mask],a[mask])
        self.stats.append(torch.cat([edges.sum(0).flatten(),torch.stack([aux,extra,neg]).detach()]))
        return aux + (extra if self.group in ('N2','N3') else 0) + (.7*neg if self.group in ('N3','N4') else 0)

    def metrics(self):
        scores={}
        for m,key in enumerate('tav'):
            y=torch.cat([target[a[:,:,m]] for _,a,target in self.records])
            p=torch.cat([z[:,:,m][a[:,:,m]] for z,a,_ in self.records])
            scores[key]=dict(n=len(y),wf1=100*f1_score(y,p,average='weighted',zero_division=0))
        self.collect=False
        return scores


def train(ds,group,seed):
    folder=ROOT/f'{ds}_{group}_{seed}'
    folder.mkdir()
    os.chdir(folder)
    reg=Context(group)
    write('job.json',dict(ds=ds,group=group,seed=seed,source=digest(Path(__file__)),
          torch=str(torch.__version__),cuda=torch.version.cuda,uuid=os.environ['CUDA_VISIBLE_DEVICES'],
          weight=.7,aux='sum',pair='strict_both',warmup=0))
    if ds in ('iemocap','meld'):
        archive=BASE/'O2_KDHigh_20261213'/ds
        sys.path[:0]=[str(archive/'code'),str(archive)]
        import kd
        for name in ('base','code','source_commit.txt'):
            Path(name).symlink_to(archive/name)
        cfg=kd.setup(ds,seed)
        build=kd.train.build_model
        kd.train.build_model=lambda config: reg.attach(build(config))
        def criterion(output,labels,auxiliary_weight,class_weights=None):
            assert class_weights is None
            mask=output['umask'].bool()
            return {'loss':F.cross_entropy(output['logits'][mask],labels[mask])+reg(labels,mask)}
        kd.train.dialogue_loss=criterion
        dest=folder/f'runs/{ds}_O2_seed{seed}'
        args=dict(cfg['training'],output=str(dest))
        kd.train.run_training(argparse.Namespace(**args),kd.train.MixerConfig(**cfg['model']))
        net=kd.reload_model(cfg,dest/'best_test.pt')
        reg.collect=True
        score=kd.train.evaluate(net,kd.loader(cfg,'test'),'cpu')
        assert score==read(dest/'best_test_predictions.json')
        best=read(dest/'best_test_metrics.json')
        result=dict(epoch=best['epoch'],peak=100*best['weighted_f1'])
    else:
        from experiments.o2_m3ed import run
        cfg=read(BASE/f'O2_M3ED_{ds.upper()}Peak_20261214/peak0.0_{seed}/config.json')
        raw=Path('/data2/yb/datasets/M3ED/official')
        assert digest(raw/cfg['pickle'])==cfg['sha256']
        data=run.load(raw,raw/cfg['pickle'])
        write('baseline_config.json',cfg)
        curve=[]
        def record(net,epoch):
            val=run.score(net,data['test'],'cuda')['wf1']
            if not curve or val>max(curve):
                torch.save(net.state_dict(),'peak.pt')
            curve.append(val)
            write('curve.json',curve)
        net=run.fit(data,None,seed,'cuda',cfg['epochs'],folder,lr=cfg['lr'],
                    dropout=cfg['dropout'],batch_size=cfg['batch_size'],epoch_hook=record,regularizer=reg)
        net.load_state_dict(torch.load('peak.pt',map_location='cuda',weights_only=True))
        reg.collect=True
        assert run.score(net,data['test'],'cuda')['wf1']==max(curve)
        result=dict(epoch=curve.index(max(curve))+1,peak=max(curve),val_selected=read(Path('metrics.json'))['test']['wf1'])
    result['aux']=reg.metrics()
    stats=torch.stack(reg.stats)
    assert stats.isfinite().all()
    result['edges']=stats[:,:9].sum(0).reshape(3,3).tolist()
    result['terms']=stats[:,9:].mean(0).tolist()
    write('verified.json',result)
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    ds,group,seed=sys.argv[1:]
    assert ds in ('iemocap','meld','f1') and group in ('N1','N2','N3','N4') and int(seed) in (0,1,42)
    train(ds,group,int(seed))
