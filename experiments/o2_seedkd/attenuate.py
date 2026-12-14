"""Fixed half interpolation toward TV. Use only train labels for the mass control."""
from pathlib import Path
import json
import sys
from statistics import mean,stdev
import torch
from sklearn.metrics import f1_score
from .folds import restore,kd,cfg,seeds,ids

base=Path('../O2_KDStage_20261214')
modes=('mixTV','massTV')


def control(p,q,y):
    true=torch.nn.functional.one_hot(y,p.shape[-1]).bool()
    other=p.double().masked_fill(true,0.)
    assert (other.sum(-1)>0).all()
    mass=(other/other.sum(-1,keepdim=True)*(1.-q[true].double()[:,None])).float()
    mass[true]=q[true]
    assert torch.equal(mass[true],q[true])
    for v in (mass,q):
        assert torch.isfinite(v).all() and v.min()>=0
        torch.testing.assert_close(v.sum(-1),torch.ones(len(v)))
    return mass


@torch.inference_mode()
def prepare():
    nets=[restore(base/f'teacher_{s}') for s in seeds]
    old=torch.load(base/'kd100.pt',map_location='cpu',weights_only=True)
    assert list(old)==ids
    targets={m:{} for m in modes}
    for b in kd.loader(cfg,'train'):
        tv=dict(b,a=torch.zeros_like(b['a']))
        tv.pop('physical_available',None)
        prob=torch.stack([n(tv)['logits'].softmax(-1) for n in nets]).mean(0)
        for j,k in enumerate(b['dialogue_ids']):
            p,y=old[k]
            mask=b['umask'][j].bool()
            assert torch.equal(y,b['labels'][j,mask])
            q=(p+prob[j,mask])/2
            for m,v in zip(modes,(q,control(p,q,y))):
                targets[m][k]=(v,y)
    stats={}
    for m,bank in targets.items():
        assert list(bank)==ids
        torch.save(bank,m+'.pt')
        p,y=zip(*bank.values())
        p,y=torch.cat(p),torch.cat(y)
        assert p.shape==(5810,6)
        stats[m]=dict(true=float(p[torch.arange(len(y)),y].mean()),entropy=float(torch.special.entr(p).sum(-1).mean()),
                      acc=100*float((p.argmax(-1)==y).double().mean()))
    Path('targets.json').write_text(json.dumps(stats))
    print(stats)


@torch.inference_mode()
def shuffle():
    old=torch.load(base/'kd100.pt',weights_only=True)
    matched=torch.load('massTV.pt',weights_only=True)
    assert list(old)==list(matched)==ids
    p,y=zip(*old.values())
    lengths=list(map(len,y))
    p,y=torch.cat(p),torch.cat(y)
    q=torch.cat([matched[k][0] for k in ids])
    gen=torch.Generator().manual_seed(2025)
    for label in y.unique():
        ix=torch.where(y==label)[0]
        q[ix]=q[ix[torch.randperm(len(ix),generator=gen)]]
    z=control(p,q,y)
    torch.save(dict(zip(ids,zip(z.split(lengths),y.split(lengths)))),'shuffleTV.pt')


@torch.inference_mode()
def report(groups=('kd100',*modes,'shuffleTV')):
    result={}
    for mode in groups:
        rows=[]
        for s in seeds:
            folder=(base if mode=='kd100' else Path('.'))/f'{mode}_{s}'
            info=kd.read(folder/'config.json')
            assert info['targets']==kd.digest(folder.parent/(mode+'.pt')) and info['train_ids']==ids
            net=restore(folder)
            r=dict(seed=s)
            for split in ('train','test'):
                pred=[[],[]]
                labels=[]
                for b in kd.loader(cfg,split):
                    mask=b['umask'].bool()
                    labels.append(b['labels'][mask])
                    tv=dict(b,a=torch.zeros_like(b['a']))
                    tv.pop('physical_available',None)
                    for i,x in enumerate((b,tv)):
                        pred[i].append(net(x)['logits'][mask].argmax(-1))
                y=torch.cat(labels)
                assert len(y)==(5810 if split=='train' else 1623)
                full,tv=[100*f1_score(y,torch.cat(v),average='weighted') for v in pred]
                r[split]=dict(full=full,tv=tv,drop=full-tv)
            r['gap']=r['train']['drop']-r['test']['drop']
            rows.append(r)
        vals=[r['test']['full'] for r in rows]
        result[mode]=dict(rows=rows,wf1=mean(vals),sd=stdev(vals),gap=mean(r['gap'] for r in rows))
        print(mode,result[mode],flush=True)
    Path('result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    {'prepare':prepare,'shuffle':shuffle,'report':report}[sys.argv[1]]()
