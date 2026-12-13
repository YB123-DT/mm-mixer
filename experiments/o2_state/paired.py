"""Paired dialogue bootstrap conditional on the original three seed checkpoints."""
import sys
from pathlib import Path

import numpy as np
from report import ROOT, cases, read, write


def metrics(counts):
    support = counts.sum(-1)
    total = support.sum(-1)
    tp = counts.diagonal(axis1=-2,axis2=-1)
    denom = support + counts.sum(-2)
    f1 = np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom>0)
    return 100*(support*f1).sum(-1)/total


def compare(root, ds):
    ref = ROOT/'dialogue_css_block_order_20261211/runs'
    cfg = read(ref/f'{ds}_O2_seed0/config.json')
    ids = {str(d):i for i,d in enumerate(cfg['test_dialogue_ids'])}
    rows = {(r['dialogue_id'],int(r['utterance_index'])):r for r in cases if r['dataset']==ds}
    keys = sorted(rows,key=lambda k:(ids[k[0]],k[1]))
    y = np.array([int(rows[k]['label']) for k in keys])
    previous = np.array([int(rows[k]['previous_same_true'] or -1) for k in keys])
    dialogue = np.array([ids[k[0]] for k in keys])
    n,c = len(ids),len(cfg['classes'])
    draws = np.random.default_rng(2025).multinomial(n,np.ones(n)/n,2000)
    w = np.concatenate([np.ones((1,n)),draws])

    def compute(pred):
        bins = (dialogue*c+y)*c+pred
        counts = np.bincount(bins,minlength=n*c*c).reshape(n,c*c)
        wf1 = metrics((w@counts).reshape(len(w),c,c))
        result=[wf1]
        for mask in ((previous>=0)&(previous!=y),previous==y,previous<0):
            total = w@np.bincount(dialogue[mask],minlength=n)
            hit = w@np.bincount(dialogue[mask & (y==pred)],minlength=n)
            result.append(100*hit/total)
        return np.array(result)

    variants = {}
    for seed in (0,1,42):
        key=f'{ds}_O2_seed{seed}'
        orig=read(ref/key/'best_test_predictions.json')
        assert orig['labels']==y.tolist()
        variants.setdefault('O2',[]).append(compute(np.array(orig['predictions'])))
        for variant in ('W2','W3'):
            replay=read(root/'runs'/variant/key/'audit.json')
            for mode in ('full','no_events'):
                name=variant if mode=='full' else variant+'_no_events'
                variants.setdefault(name,[]).append(compute(np.array(replay[mode])))
    for model,baseline in [('W2','O2'),('W3','O2'),('W2','W2_no_events'),('W3','W3_no_events')]:
        difference = np.subtract(variants[model],variants[baseline]).mean(0)
        for metric,series in zip(('WF1','shift_acc','stay_acc','first_acc'),difference):
            low,high=np.percentile(series[1:],[2.5,97.5])
            yield dict(dataset=ds,model=model,baseline=baseline,metric=metric,
                       delta=series[0],low=low,high=high)


if __name__=='__main__':
    write(ROOT/'o2_state_axes/paired.csv',[r for ds in ('iemocap','meld')
                                          for r in compare(Path(sys.argv[1]),ds)])
