"""Descriptive comparisons only. Oracle policies are not deployable."""
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from report import ROOT, cases, metrics, read, write


def summarize(root, ds, seed):
    key = f'{ds}_O2_seed{seed}'
    base = ROOT/'dialogue_css_block_order_20261211/runs'/key
    cfg = read(base/'config.json')
    order = {str(d):i for i,d in enumerate(cfg['test_dialogue_ids'])}
    rows = {(r['dialogue_id'],int(r['utterance_index'])):r for r in cases if r['dataset']==ds}
    keys = sorted(rows,key=lambda k:(order[k[0]],k[1]))
    y = np.array([int(rows[k]['label']) for k in keys])
    prior = np.array([int(rows[k]['previous_same_true'] or -1) for k in keys])
    shift = (prior>=0) & (y!=prior)
    stay = prior==y
    with np.load(root/'paired_replay'/f'{key}.npz') as f:
        p,q = f['W2'], f['W3']
        no_intra = f['no_intra'].argmax(1)
    w2,w3 = p.argmax(1),q.argmax(1)
    a = read(root/'runs/W2'/key/'audit.json')
    b = read(root/'runs/W3'/key/'audit.json')
    assert a['full'] == w2.tolist() and b['full'] == w3.tolist()
    assert read(base/'best_test_predictions.json')['labels']==y.tolist()
    methods = dict(W2=w2,W3=w3,W2_no_intra=no_intra,W2_no_state=np.array(a['no_state']),
                   mixture=(p+q).argmax(1),oracle_shift=np.where(shift,w3,w2),
                   oracle_correct=np.where(w3==y,w3,w2))
    scores = []
    flips = []
    for name, pred in methods.items():
        result = metrics(ds,seed,rows,keys,y.tolist(),pred.tolist(),cfg['classes'])
        scores.append(dict(dataset=ds,seed=seed,mode=name,
                           **{k:result[k] for k in ('wf1','acc','shift_acc','stay_acc','her')}))
        for group,mask in [('shift',shift),('stay',stay),('first',prior<0)]:
            fix = mask & (pred==y) & (w2!=y)
            harm = mask & (pred!=y) & (w2==y)
            flips.append(dict(dataset=ds,seed=seed,mode=name,group=group,n=int(mask.sum()),
                              fixed=int(fix.sum()),broken=int(harm.sum()),net=int(fix.sum()-harm.sum()),
                              disagreement=int(((pred!=w2)&mask).sum())))
    return scores,flips


if __name__=='__main__':
    dest=ROOT/'o2_state_axes'
    for ds in ('iemocap','meld'):
        runs = [summarize(Path(sys.argv[1]),ds,seed) for seed in (0,1,42)]
        for k,table in enumerate(('policies','flips')):
            results=[]
            for group in zip(*(r[k] for r in runs)):
                results.extend(group)
                results.append({name:('mean' if name=='seed' else v if isinstance(v,str)
                                else mean(r[name] for r in group)) for name,v in group[0].items()})
            write(dest/f'{ds}_{table}.csv', results)
