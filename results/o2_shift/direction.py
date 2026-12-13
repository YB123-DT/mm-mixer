"""Direction of context-induced changes on the fixed O2 disagreement cohorts."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from history_score import OUT, ROOT, cases, read


def center(p):
    assert np.all(p > 0) and np.allclose(p.sum(1), 1)
    z = np.log(p.astype(float))
    return z - z.mean(1, keepdims=True)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def signals(full, single, prior):
    f, s = center(full), center(single)
    prev = f[prior.clip(min=0)]
    delta = f - s
    a, b = f.argmax(1), s.argmax(1)
    i = np.arange(len(a))
    # Difference of opposing margins equals the margin of the summed logits.
    return dict(confidence=single.max(1)-full.max(1),
                toward_previous=(unit(delta)*unit(prev)).sum(1),
                current_conflict=1-(unit(s)*unit(prev)).sum(1),
                pair_margin=(s[i,b]-s[i,a])-(f[i,a]-f[i,b]))


def concordance(x, target, ids, size):
    pos, neg = x[target], x[~target]
    diff = pos[:, None]-neg[None, :]
    idx = ids[target,None]*size + ids[None,~target]
    return np.bincount(idx.ravel(), ((diff>0)+0.5*(diff==0)).ravel(),
                       minlength=size*size).reshape(size,size)


def assess(root,ds,seed,ref,draws):
    key = f'{ds}_O2_seed{seed}'
    base = ROOT/'dialogue_css_block_order_20261211/runs'/key
    cfg = read(base/'config.json')
    order = {str(d):i for i,d in enumerate(cfg['test_dialogue_ids'])}
    rows = {(r['dialogue_id'],int(r['utterance_index'])):r for r in cases if r['dataset']==ds}
    keys = sorted(rows,key=lambda k:(order[k[0]],k[1]))
    idx = {k:i for i,k in enumerate(keys)}
    ids = np.array([order[d] for d,t in keys])
    prev = np.array([idx[d,int(rows[d,t]['previous_same'])] if rows[d,t]['previous_same']
                     else -1 for d,t in keys])
    assert (prev < np.arange(len(keys))).all()
    with np.load(root/'confidence'/f'{key}.npz') as f:
        full, single = f['full'], f['self']
    a,b = full.argmax(1),single.argmax(1)
    assert a.tolist() == read(base/'best_test_predictions.json')['predictions']
    assert b.tolist() == read(root/'masked'/f'{key}.json')['predictions']
    scores = signals(full,single,prev)
    eligible = (prev>=0) & (a!=b)
    repeat = eligible & (a==a[prev.clip(min=0)])
    y = np.array([int(rows[k]['label']) for k in keys])
    assert y.tolist() == read(base/'best_test_predictions.json')['labels']
    results, bootstrap, switches = [],{},[]
    for group,mask in [('disagree',eligible),('repeat',repeat)]:
        keep = mask & ((a==y) | (b==y))
        target = b[keep]==y[keep]
        check = ref[ds, str(seed), group]
        assert [target.sum(),(~target).sum()]==[int(check[k]) for k in ('only_self_correct','only_full_correct')]
        n = len(order)
        draws.setdefault(n,np.random.default_rng(2025).multinomial(n,np.ones(n)/n,2000))
        w = draws[n].astype(float)
        denominator = (w @ np.bincount(ids[keep][target],minlength=n))*(w @ np.bincount(ids[keep][~target],minlength=n))
        for name,values in scores.items():
            x = values[keep]
            matrix = concordance(x,target,ids[keep],n)
            auc = matrix.sum()/(target.sum()*(~target).sum())
            if name=='confidence':
                assert abs(auc-float(check['auroc']))<=0.000005
            boot = ((w @ matrix)*w).sum(1)
            bootstrap[group,name] = np.divide(boot,denominator,out=np.full(len(w),np.nan),where=denominator>0)
            results.append(dict(dataset=ds,seed=seed,group=group,signal=name,
                                positives=int(target.sum()),negatives=int((~target).sum()),auc=auc))
        for name in ('confidence','pair_margin'):
            switch = mask & (scores[name]>0)
            fix = switch & (b==y)
            harm = switch & (a==y)
            switches.append(dict(dataset=ds,seed=seed,group=group,signal=name,
                                 switched=int(switch.sum()),fixed=int(fix.sum()),broken=int(harm.sum())))
    strata = []
    for context, changed in [('shift',True),('stay',False)]:
        part = eligible & ((y != y[prev.clip(min=0)]) == changed)
        for subgroup, select in [('all',part),('repeat',part & repeat),('other',part & ~repeat)]:
            good = select & (a==y)
            bad = select & (b==y)
            x = scores['toward_previous']
            pairs = x[bad,None]-x[None,good]
            strata.append(dict(dataset=ds,seed=seed,context=context,subgroup=subgroup,
                               n=int(select.sum()),rescued=int(good.sum()),harmed=int(bad.sum()),
                               toward_auc=float(((pairs>0)+0.5*(pairs==0)).mean()) if pairs.size else ''))
    changes = Counter()
    for i in np.flatnonzero(eligible):
        names=cfg['classes']
        outcome='rescued' if a[i]==y[i] else 'harmed' if b[i]==y[i] else 'both_wrong'
        changes[names[b[i]],names[a[i]],outcome]+=1
    return results,bootstrap,switches,changes,strata


def write(name, rows):
    with (OUT/f'direction_{name}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})


if __name__=='__main__':
    ref={(r['dataset'],r['seed'],r['subset']):r for r in csv.DictReader((OUT/'confidence_auc.csv').open())}
    details,summary,policies,pairs,strata=[],[],[],[],[]
    for ds in ('iemocap','meld'):
        draws={}
        runs=[assess(Path(sys.argv[1]),ds,s,ref,draws) for s in (0,1,42)]
        for scores,_,switches,_,groups in runs:
            strata.extend(groups)
            details.extend(scores)
            policies.extend(switches)
        for group,name in runs[0][1]:
            def average(signal):
                return mean(r['auc'] for r in details if (r['dataset'],r['group'],r['signal'])==(ds,group,signal))
            delta=np.mean([boot[group,name]-boot[group,'confidence'] for _,boot,_,_,_ in runs],axis=0)
            low,high=np.nanpercentile(delta,[2.5,97.5])
            summary.append(dict(dataset=ds,group=group,signal=name,auc=average(name),
                                diff=average(name)-average('confidence'),low=low,high=high))
        counts=sum((r[3] for r in runs),Counter())
        for src,dst in sorted(set((x,y) for x,y,_ in counts)):
            pairs.append(dict(dataset=ds,self_only=src,full=dst,**{
                g:counts[src,dst,g] for g in ('rescued','harmed','both_wrong')}))
    for name,table in [('seeds',details),('summary',summary),('switch',policies),('pairs',pairs),('strata',strata)]:
        write(name,table)
