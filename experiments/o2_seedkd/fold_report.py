"""Cache session-specific targets and audit post-training predictions."""
from statistics import mean, stdev
from .folds import kd,tr,seeds,modes,session,ids,restore,cfg
from pathlib import Path
import torch
import json
import sys


@torch.inference_mode()
def prepare():
    targets={m:{} for m in modes}
    audit={}
    for fold in range(1,5):
        paths=[Path(f'{fold}_{s}') for s in seeds]
        seen={k for k in ids if session[k]!=fold}
        for d in paths:
            assert set(kd.read(d/'config.json')['train_ids'])==seen
        nets=[restore(d) for d in paths]
        for b in kd.loader(cfg,'train'):
            prob=torch.stack([net(b)['logits'].softmax(-1) for net in nets])
            for j,k in enumerate(b['dialogue_ids']):
                for mode,assigned in [('oof',session[k]),('seen',session[k]%4+1)]:
                    if fold!=assigned:
                        continue
                    assert (k in seen)==(mode=='seen') and k not in targets[mode]
                    mask=b['umask'][j].bool()
                    targets[mode][k]=(prob[:,j,mask].clone(),b['labels'][j,mask].clone())
    for mode,bank in targets.items():
        assert set(bank)==set(ids)
        p=torch.cat([bank[k][0] for k in ids],dim=1)
        y=torch.cat([bank[k][1] for k in ids])
        assert p.shape==(3,5810,6)
        q=p.mean(0)
        torch.testing.assert_close(q.sum(-1),torch.ones(len(y)))
        pred=p.argmax(-1)
        ok=pred==y
        def pct(a):
            return 100*a.double().mean().item()
        audit[mode]=dict(accuracy=pct(ok),oracle=pct(ok.any(0)),ensemble=pct(q.argmax(-1)==y),
            disagreement=pct((pred!=pred[0]).any(0)),one_right=pct(ok.sum(0)==1),
            all_wrong=pct(~ok.any(0)),entropy_nats=float(torch.special.entr(q).sum(1).mean()),
            mean_teacher_entropy=float(torch.special.entr(p).sum(2).mean()),
            true_prob=float(q[torch.arange(len(y)),y].mean()),
            error_jaccard=mean(float((~ok[i]&~ok[j]).sum()/(~ok[i]|~ok[j]).sum())
                               for i,j in [(0,1),(1,2),(0,2)]) if (~ok).any() else None)
        cache={k:(bank[k][0].mean(0),bank[k][1]) for k in ids}
        torch.save(cache,mode+'.pt')
    print(audit)
    Path('audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))


@torch.inference_mode()
def report():
    out=dict(selection='epoch_100',train=kd.read(Path('audit.json')))
    nets={m:[restore(Path(f'{m}_{s}')) for s in seeds] for m in modes}
    test=kd.loader(cfg,'test')
    for m,models in nets.items():
        rows=[]
        for s,net in zip(seeds,models):
            r=tr.evaluate(net,test,'cpu')
            assert len(r.pop('labels'))==len(r.pop('predictions'))==1623
            rows.append(dict(seed=s,**r))
        vals=[100*r['weighted_f1'] for r in rows]
        out[m]=dict(runs=rows,wf1_mean=mean(vals),wf1_sd=stdev(vals),
                    acc_mean=100*mean(r['accuracy'] for r in rows))
        print(m,vals,mean(vals),stdev(vals),out[m]['acc_mean'])
    Path('results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    {'prepare':prepare,'report':report}[sys.argv[1]]()
