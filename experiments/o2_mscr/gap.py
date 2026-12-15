"""IEMOCAP matched-split experiment. Gate data never include Session 5."""
import argparse
import csv
import math
import os
import random
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from mscr import Regularizer, dominance, settings
from zkd import IE, ROOT, digest, read, write

sys.path[:0]=[str(IE/'code'),str(IE)]
import kd
tr=kd.train


def partition(ids):
    rng=random.Random(2025)
    held=set()
    for session in range(1,5):
        pool=sorted(k for k in ids if k.startswith(f'Ses0{session}'))
        held.update(rng.sample(pool,6))
    assert len(ids)==120 and len(held)==24 and all(k[:5] in ('Ses01','Ses02','Ses03','Ses04') for k in ids)
    return [k for k in ids if k not in held],[k for k in ids if k in held]


def estimate(counts):
    # Ratio of summed paired correctness differences to eligible utterances.
    # Cluster standard error of the ratio, with one cluster per dialogue.
    d,n=counts.double().unbind(-1)
    rate=d.sum(0)/n.sum(0)
    se=((d-rate*n).square().sum(0)*len(d)/(len(d)-1)).sqrt()/n.sum(0)
    assert rate.isfinite().all() and se.isfinite().all()
    return rate,se


@torch.no_grad()
def measure(net,loader,device):
    rows=[]
    for b in loader:
        b=tr.move_batch(b,device)
        out=net(b)
        a=out['physical_available']
        valid=b['umask'].bool() & (a.sum(-1)>=2)
        hit=(out['logits'].argmax(-1)==b['labels']).float()
        per=[]
        for m in range(3):
            ok=valid & a[...,m]
            mask=a.clone()
            mask[...,m] &= ~ok
            pred=net(b,dropped_available_override=mask)['logits'].argmax(-1)
            diff=hit-(pred==b['labels']).float()
            per.append(torch.stack([(diff*ok).sum(1),ok.sum(1)],1))
        rows.append(torch.stack(per,1))
    return estimate(torch.cat(rows))


def decide(train,held):
    gap=train[0]-held[0]
    se=torch.hypot(train[1],held[1])
    return gap,se,gap>1.645*se


def check():
    x=torch.tensor([[.1,.4,.2],[.3,.2,.1]],requires_grad=True)
    a=torch.tensor([[1,1,1],[1,0,1]],dtype=torch.bool)
    v=dominance(x,a,10.,torch.tensor([False,True,False]))
    torch.testing.assert_close(v,torch.tensor([.4,0.]))
    v.sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor([[0.,1.,0.],[0.,0.,0.]]))
    torch.testing.assert_close(dominance(x,a,10.,torch.ones(3,dtype=torch.bool)),dominance(x,a,10.))
    z=torch.zeros(3)
    assert decide((torch.tensor([.3,.01,-.2]),z+.05),(z,z))[2].tolist()==[True,False,False]


def train(group,seed):
    folder=ROOT/f'{group}_{seed}'
    folder.mkdir()
    os.chdir(folder)
    for name in ('base','code','source_commit.txt'):
        Path(name).symlink_to(IE/name)
    cfg=kd.setup('iemocap',seed)
    fit,held=partition(cfg['train_dialogue_ids'])
    assert not set(fit+held).intersection(cfg['test_dialogue_ids'])
    args=cfg['training']
    assert not args['normalization_modalities'] and not args['class_weight']
    def loader(ids):
        dataset=tr.CSSDialogueDataset(args['pickle'],'iemocap','train',dialogue_ids=ids)
        assert dataset.dialogue_ids==ids
        return tr.DataLoader(dataset,batch_size=32,collate_fn=tr.collate_dialogues,
                             generator=torch.Generator().manual_seed(2025))
    loaders=[loader(ids) for ids in (fit,held)]
    write('job.json',dict(group=group,seed=seed,fit=fit,held=held,split_seed=2025,
          threshold=1.645,params=settings('M4_nodetach'),source=digest(Path(__file__)),
          gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=str(torch.__version__)))
    reg=Regularizer(seed,3,'M4_nodetach')
    build=tr.build_model
    evaluate=tr.evaluate
    if group!='CE':
        tr.build_model=lambda config:reg.attach(build(config))
    if group in ('Gap','Syn'):
        reg.dom_mask=torch.zeros(3,dtype=torch.bool,device='cuda')
    def criterion(output,labels,auxiliary_weight,class_weights=None):
        mask=output['umask'].bool()
        ce=F.cross_entropy(output['logits'][mask],labels[mask])
        return {'loss':ce if group=='CE' else ce+reg(labels,mask)}
    trace=[]
    def on_epoch(net,test_loader,device):
        net.eval()
        train,hold=[measure(net,l,device) for l in loaders]
        gap,se,chosen=decide(train,hold)
        if group=='Gap':
            reg.dom_mask=chosen
        trace.append([len(trace)+1,*train[0].tolist(),*hold[0].tolist(),*gap.tolist(),
                      *se.tolist(),*chosen.int().tolist()])
        return evaluate(net,test_loader,device)
    tr.dialogue_loss=criterion
    tr.evaluate=on_epoch
    dest=folder/'runs/iemocap_O2_seed{}'.format(seed)
    args=argparse.Namespace(**dict(args,train_ids=fit,output=str(dest)))
    tr.run_training(args,tr.MixerConfig(**cfg['model']))
    tr.evaluate=evaluate
    kd.run('verify','iemocap',seed)
    saved=read(dest/'config.json')
    assert saved['train_dialogue_ids']==fit and saved['test_dialogue_ids']==cfg['test_dialogue_ids']
    assert len(trace)==100 and (group=='CE' or reg.epoch==100)
    with open('gap.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['epoch']+[f'{key}_{m}' for key in ('fit','held','gap','se','next') for m in 'tav'])
        w.writerows(trace)
    best=read(dest/'best_test_metrics.json')
    write('verified.json',dict(epoch=best['epoch'],peak=100*best['weighted_f1']))


if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        group,seed=sys.argv[1:]
        assert group in ('CE','M4','Syn','Gap') and int(seed) in (0,1,42)
        train(group,int(seed))
