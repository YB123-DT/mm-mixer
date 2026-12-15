"""Audit train-only correspondence with independent annotations."""
from pathlib import Path
import csv
import json
import pickle

import torch
from torch.nn.functional import one_hot
from agreement import inputs,read
from human import m3_train,CODES,M3_LABELS,IEM_LABELS
from hashlib import sha256

BASE = Path('../O2_KDHigh_20261213/iemocap')
M3 = Path('/data2/yb/datasets/M3ED/official')


def votes(ds,y,keys,names):
    if ds=='iemocap':
        assert names==[k.lower() for k in IEM_LABELS]
        cfg=read(BASE/'base/iemocap_O2_seed0/config.json')
        raw=Path(cfg['training']['pickle']).read_bytes()
        assert sha256(raw).hexdigest()==cfg['pickle_sha256']
        data=pickle.loads(raw,encoding='latin1')
        assert set(data[10])==set(keys) and set(keys).isdisjoint(data[11])
        ann=read('iem_train.json')
        lines=[ann[k] for d in keys for k in data[0][d]]
        assert len(lines)==len(y)
        valid=torch.tensor([r[0]!='xxx' for r in lines])
        assert (~valid).sum()==52 and (y[~valid]==0).all()
        assert all(r[0] in (CODES[label],'xxx') for r,label in zip(lines,y.tolist()))
    else:
        assert names==M3_LABELS
        ann=m3_train(M3)
        assert set(keys)==set(ann)
        lines=[r for k in keys for r in ann[k]]
        assert [row[0] for row in lines]==y.tolist()
        valid=torch.ones(len(lines),dtype=torch.bool)
    counts = torch.tensor([line[1:] for line in lines])
    return counts[:,1:]/counts[:,:1],valid


def prepare():
    for ds,p,y,names in inputs():
        cache = BASE/'T1_A1/iemocap.pt' if ds=='iemocap' else Path('../O2_M3E_20261214/f4.pt')
        data = torch.load(cache,weights_only=False)
        lengths = [len(v[1]) if ds=='iemocap' else v.shape[1] for v in data.values()]
        if ds=='iemocap':
            assert torch.equal(p.mean(1),torch.cat([v[0] for v in data.values()]))
        h,valid=votes(ds,y,list(data),names)
        assert torch.isfinite(h).all() and h.shape==p.mean(1).shape
        bundle=dict(p=p,y=y,h=h,valid=valid,keys=list(data),lengths=lengths,names=names)
        torch.save(bundle,ds+'.bundle')
        yield ds,bundle


def diagnostics(ds,b):
    q,y,h,valid=b['p'].mean(1),b['y'],b['h'],b['valid']
    c=q.shape[1]
    indices=torch.arange(len(y))
    rival=q.masked_fill(one_hot(y,c).bool(),-1).argmax(1)
    support=h[indices,rival]>0
    any_other=h.masked_fill(one_hot(y,c).bool(),0).sum(1)>0
    wrong=q.argmax(1)!=y
    py=q[indices,y]
    agree=(b['p'].masked_fill(one_hot(y,c)[:,None].bool(),-1).argmax(2)==rival[:,None]).all(1)
    for group,mask in dict(all=valid,wrong=wrong,correct=~wrong,any_other=any_other,
                           consensus=agree,split=~agree,wrong_consensus=wrong&agree,
                           wrong_split=wrong&~agree).items():
        take=mask&valid
        strata=y*51+(py*50).long()
        ids=indices[take]
        expected=0.
        for g in strata[take].unique():
            m=ids[strata[take]==g]
            share=one_hot(rival[m],c).float().mean(0)
            expected+=float(((h[m]>0).float()*share).sum())
        yield [ds,group,int(take.sum()),int((take&support).sum()),round(100*float(support[take].float().mean()),3),
               round(100*expected/len(ids),3),round(100*float(any_other[take].float().mean()),3),
               round(100*float(py[take].mean()),3)]


if __name__=='__main__':
    with open('train_audit.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('dataset subset n endorsed pct matched_expected_pct any_alt_pct true_prob_pct'.split())
        for ds,b in prepare():
            for row in diagnostics(ds,b):
                print(*row,flush=True)
                writer.writerow(row)
