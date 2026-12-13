"""Validate the requested Ses05 seed sweep against its existing seed 42 runs."""
from pathlib import Path
from statistics import mean,stdev
from math import isfinite
import json,csv

root=Path('results/o2_csskd_seeds')
old=root.parent/'o2_csskd_ses05'
def read(p):
    return json.loads(p.read_text())

def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

assert (root/'source_commit.txt').read_bytes()==(old/'source_commit.txt').read_bytes()
rows=[]
summary=[]
for mode in ('baseline','kd','pgm'):
    for seed in (42,43,44,45):
        p=(old if seed==42 else root)/'runs'/f'{mode}-Ses05-iemocap_O2_seed{seed}'
        c=read(p/'config.json')
        if seed==42:
            ref=c
        for k in ('model','distillation','parameter_count','pickle_sha256','train_dialogue_ids','test_dialogue_ids','source_commit'):
            assert c[k]==ref[k],k
        assert c['training']==dict(ref['training'],seed=seed,output=c['training']['output'])
        assert c['model']['causal'] and c['distillation']['mode']==mode
        assert len(c['test_dialogue_ids'])==31 and all(d.startswith('Ses05') for d in c['test_dialogue_ids'])
        v=read(p/'verify.json')
        assert v['reloaded'] and v['n']==1623 and v['mode']==mode
        assert read(p/'status.json')['state']=='complete'
        h=read(p/'history.json')
        assert [r['epoch'] for r in h]==list(range(1,101))
        assert all(isfinite(r['weighted_f1']) and isfinite(r['train_loss']) for r in h)
        peak=max(h,key=lambda r:r['weighted_f1'])
        b=read(p/'best_test_metrics.json')
        assert b['epoch']==peak['epoch'] and b['weighted_f1']==peak['weighted_f1']
        rows.append(dict(mode=mode,seed=seed,epoch=peak['epoch'],wf1=100*peak['weighted_f1'],
            acc=100*peak['accuracy'],macro=100*peak['macro_f1'],fixed=100*h[19]['weighted_f1'],
            **dict(zip(c['classes'],[100*x for x in peak['class_f1']]))))
    g=rows[-4:]
    x=[r['wf1'] for r in g]
    summary.append(dict(mode=mode,mean=mean(x),sample_sd=stdev(x),new_three=mean(x[1:]),
                        delta_vs_o2=mean(x)-summary[0]['mean'] if summary else 0,
                        wins_vs_o2=sum(a>b['wf1'] for a,b in zip(x,rows[:4])),
                        fixed20=mean(r['fixed'] for r in g)))
    print(mode,[(round(r['wf1'],4),r['epoch']) for r in g],summary[-1])
save('scores.csv',rows)
save('summary.csv',summary)
