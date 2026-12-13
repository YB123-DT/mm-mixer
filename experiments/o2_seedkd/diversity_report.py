"""Compute paired changes in teacher predictions, soft targets and student flips."""
import csv
import itertools
from pathlib import Path

import torch
from sklearn.metrics import f1_score
import kd
from generations import first

torch.set_num_threads(1)
out = Path('diversity')
stats, changes = [], []


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def pct(x):
    return round(100*x.double().mean().item(), 5) if x.numel() else None


def wf(y, pred):
    return 100*f1_score(y.numpy(),pred.numpy(),average='weighted')


def metrics(split,group,gen,p,y):
    p = p.double()
    q = p.mean(1)
    pred = p.argmax(-1)
    agree = (pred == pred[:,:1]).all(1)
    error = pred.ne(y[:,None])
    js = entropy(q)-entropy(p).mean(1)
    assert js.min()>-1e-6
    jaccard, joint = [], []
    for a,b in itertools.combinations(error.T,2):
        jaccard.append((a&b).sum()/(a|b).sum())
        joint.append((a&b).double().mean())
    target=q.gather(1,y[:,None]).flatten()
    avg_wf=sum(wf(y,v) for v in pred.T)/p.size(1)
    pooled=wf(y,q.argmax(1))
    row=dict(split=split,group=group,teachers=gen,n=len(y),js=js.mean().item(),
             agree=pct(agree),error_jaccard=pct(torch.stack(jaccard)),
             both_wrong=pct(torch.stack(joint)),all_wrong=pct(error.all(1)),
             exactly_mixed=pct(error.any(1)&~error.all(1)),mean_teacher_acc=pct(~error),
             mean_teacher_wf1=avg_wf,pooled_wf1=pooled,ensemble_gain=pooled-avg_wf,
             true_mass=pct(target),entropy=entropy(q).mean().item(),
             effective_non_target=pct(.3*(1-target)))
    stats.append(row)
    print(split,group,gen,*[round(v,4) for v in list(row.values())[4:]])
    return agree,js


for split in ('train','test'):
    for g in ('T3','P01','P02','P12'):
        old,new,y=torch.load(out/f'{split}_{g}.pt',map_location='cpu',weights_only=True)
        a,j=metrics(split,g,'G0',old,y)
        b,k=metrics(split,g,'G1',new,y)
        if split!='test':
            continue
        for seed in kd.SEEDS:
            key=f'iemocap_O2_seed{seed}'
            def correct(folder):
                ref=kd.read(folder/key/'best_test_predictions.json')
                assert ref['labels']==y.tolist()
                return torch.tensor(ref['predictions'])==y
            c=correct(first(g,seed))
            d=correct(Path('multi_retry')/g/'runs')
            for tag,mask in [('agree_both',a&b),('converged',~a&b),('diverged',a&~b),
                             ('disagree_both',~a&~b),('JS_down',k<j),('JS_up_or_tied',k>=j)]:
                changes.append(dict(group=g,seed=seed,subset=tag,n=int(mask.sum()),
                                    fixed=int((~c&d&mask).sum()),broken=int((c&~d&mask).sum())))
for file,rows in [('diversity.csv',stats),('flips.csv',changes)]:
    with (out/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
