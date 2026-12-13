"""Describe fixed O2 teachers and paired student outcomes without fitting a selector."""
import csv
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

root = Path('evidence')
rows, reliability = [], []
torch.set_num_threads(1)


def pct(x):
    return round(100*x.double().mean().item(), 4) if x.numel() else ''


def analyze(ds, split):
    data = torch.load(root/f'{ds}_{split}.pt',map_location='cpu',weights_only=True)
    y, p, slots = data['y'], data['p'].double(), data['slots'].double()
    n = len(y)
    conf, pred = p.max(-1)
    correct = pred == y[:,None]
    agree = (pred==pred[:,:1]).all(1)
    mean = p.mean(1)
    ensemble = mean.argmax(1)==y
    pick = correct.gather(1,conf.argmax(1,keepdim=True)).flatten()
    js = (p*(p.clamp_min(1e-30).log()-mean[:,None].clamp_min(1e-30).log())).sum(-1).mean(1)
    top = mean.topk(2).indices
    pair = slots.gather(-1,top[:,None,None,:].expand(-1,3,3,-1))
    margin = pair[...,0]-pair[...,1]
    magnitude = margin.abs()
    dominant = margin.argmax(2)
    change = (dominant!=dominant[:,:1]).any(1)
    shares = margin/magnitude.sum(-1,keepdim=True).clamp_min(1e-12)
    # Require opposing contributions of at least 10% of absolute slot margins.
    flip = (shares.max(1).values>=.1)&(shares.min(1).values<=-.1)
    assert not flip[~data['available']].any()
    all_present = data['available'].all(1)
    assert torch.all(mean.argmax(1)[agree] == pred[agree,0])
    if split=='test':
        a = data['single']==y[:,None]
        b = data['multi']==y[:,None]

    def add(tag, mask):
        r=dict(dataset=ds,split=split,group=tag,n=int(mask.sum()),teacher_acc=pct(correct[mask]),
               mean_prob_acc=pct(ensemble[mask]),max_conf_acc=pct(pick[mask]),
               mean_js=round(js[mask].mean().item(),7) if mask.any() else '',
               dominant_change=pct(change[mask]),strong_flip=pct(flip.any(1)[mask]))
        for m, f in zip('TAV',flip.T):
            r['flip_'+m]=pct(f[mask])
        if split=='test':
            r.update(single_acc=pct(a[mask]),multi_acc=pct(b[mask]),
                     gain=int((b[mask]&~a[mask]).sum()),loss=int((a[mask]&~b[mask]).sum()))
            for i,seed in enumerate([0,1,42]):
                r['net_'+str(seed)]=int(b[mask,i].sum()-a[mask,i].sum())
        rows.append(r)

    add('all',torch.ones(n,dtype=torch.bool))
    for count in range(4):
        add(f'correct_{count}',correct.sum(1)==count)
    for q, ix in enumerate(js.argsort().tensor_split(4),1):
        mask=torch.zeros(n,dtype=torch.bool)
        mask[ix]=True
        add(f'JS_Q{q}',mask)
    add('agree',agree)
    add('disagree',~agree)
    add('agree_complete',agree&all_present)
    add('agree_correct',agree&ensemble)
    add('agree_wrong',agree&~ensemble)
    for label, feature in [('dominant',change),('flip',flip.any(1))]:
        add('agree_'+label,agree&feature)
        add('agree_no_'+label,agree&~feature)
    for tag, mask in [('all',torch.ones_like(agree)),('disagree',~agree)]:
        truth=correct[mask].flatten()
        scores=conf[mask].flatten()
        auroc=roc_auc_score(truth.numpy(),scores.numpy()) if truth.unique().numel()==2 else ''
        reliability.append(dict(dataset=ds,split=split,group=tag,n=int(mask.sum()),
            mean_conf_correct=pct(scores[truth]),mean_conf_wrong=pct(scores[~truth]),auroc=auroc,
            high_conf_n=int((scores>=.75).sum()),high_conf_acc=pct(truth[scores>=.75]),
            max_conf_only=int((mask&pick&~ensemble).sum()),mean_prob_only=int((mask&~pick&ensemble).sum())))


for dataset in ('iemocap','meld'):
    for partition in ('train','test'):
        analyze(dataset,partition)
for name, records in [('groups',rows),('reliability',reliability)]:
    with (root/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(max(records,key=len)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
