"""Validate per-run peaks, count paired changes and export aggregate statistics."""
from pathlib import Path
import csv
import json
import hashlib
import statistics
import numpy as np
from sklearn.metrics import f1_score


def read(path):
    return json.loads(path.read_text())


def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


peaks,summary,transfers,rescues=[],[],[],[]
for ds in ('iemocap','meld'):
    base=Path('../O2_KDHigh_20261213')/ds
    baseline=read(base/'base'/f'{ds}_O2_seed0/config.json')
    for w in ('0','1','2','all'):
        root=Path(f'{ds}_{w}')
        folders=(base/'base',base/'T1_A1/runs') if w=='0' else (root/'teachers',root/'runs')
        metadata=read((base/'T1_A1' if w=='0' else root)/(ds+'.json'))
        assert metadata['alpha']==metadata['temperature']==1
        predictions=[]
        for role,folder in zip(('teacher','student'),folders):
            wf=[]
            bank=[]
            for seed in (0,1,42):
                d=folder/f'{ds}_O2_seed{seed}'
                cfg=read(d/'config.json')
                assert all(cfg[k]==baseline[k] for k in ('classes','model','parameter_count','train_dialogue_ids','test_dialogue_ids','pickle_sha256'))
                args=cfg['training']
                if role=='teacher':
                    assert args.get('last_layer_lookahead','0')==w
                    assert hashlib.sha256((d/'best_test.pt').read_bytes()).hexdigest()==metadata['teachers'][str(seed)]
                else:
                    assert args['kd_alpha']==1 and args['kd_meta']['cache']==metadata['cache']
                    assert cfg['model']['causal'] and 'last_layer_lookahead' not in args
                h=read(d/'history.json')
                r=read(d/'best_test_predictions.json')
                if not peaks or (role=='teacher' and w=='0' and seed==0):
                    y=np.array(r['labels'])
                assert np.array_equal(y,r['labels'])
                pred=np.array(r['predictions'])
                bank.append(pred)
                epoch=read(d/'best_test_metrics.json')['epoch']
                assert len(h)==args['epochs'] and r['weighted_f1']==max(t['weighted_f1'] for t in h)==h[epoch-1]['weighted_f1']
                assert abs(r['weighted_f1']-f1_score(y,pred,average='weighted'))<1e-8
                wf.append(100*r['weighted_f1'])
                peaks.append(dict(ds=ds,window=w,role=role,seed=seed,epoch=epoch,wf1=wf[-1],acc=100*r['accuracy']))
            predictions.append(np.stack(bank)==y)
            if w=='0' and role=='student':
                ref=np.array(wf)
            delta=np.array(wf)-ref if role=='student' else None
            summary.append(dict(ds=ds,window=w,role=role,seed0=wf[0],seed1=wf[1],seed42=wf[2],
                                mean=statistics.mean(wf),sd=statistics.stdev(wf),
                                delta_vs_causal_kd=delta.mean() if delta is not None else '',
                                wins=(delta>0).sum() if delta is not None else ''))
        t,s=predictions
        if w=='0':
            t0,s0=t,s
        hard=~t0.any(0)
        rescued=hard&t.any(0)
        rescues.append(dict(ds=ds,window=w,hard=hard.sum(),teacher_any=rescued.sum(),
                            teacher_majority=(hard&(t.sum(0)>=2)).sum(),
                            baseline_hits_on_rescued=(s0&rescued).sum(),
                            student_hits_on_rescued=(s&rescued).sum(),
                            baseline_hits_elsewhere=(s0&hard&~rescued).sum(),
                            student_hits_elsewhere=(s&hard&~rescued).sum()))
        for label,mask in [('all',np.ones_like(y,dtype=bool)),('all_causal_teachers_wrong',~t0.any(0)),
                           ('teacher_wrong_to_right',~t0&t),('teacher_right_to_wrong',t0&~t)]:
            transfers.append(dict(ds=ds,window=w,group=label,n_pairs=np.broadcast_to(mask,t.shape).sum(),
                                  teacher_correct=(t&mask).sum(),student_correct=(s&mask).sum(),
                                  student_fixed=(s&~s0&mask).sum(),student_broken=(~s&s0&mask).sum()))
write('summary',summary)
write('peaks',peaks)
write('paired',transfers)
write('rescues',rescues)
