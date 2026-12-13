"""Verify exact Ses05 protocol and distinguish fixed epoch from descriptive peaks."""
from pathlib import Path
import csv,json,statistics as stats,math
root=Path('results/o2_csskd_ses05')
def read(p):
    return json.loads(p.read_text())
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
rows=[]
for m in ('baseline','aux','kd','pgm','weighted'):
    for s in (0,1,42):
        tag=f'iemocap_O2_seed{s}'
        ref=root.parent/'dialogue_css_block_order_20261211/runs'/tag
        p=root/'runs'/f'{m}-Ses05-{tag}'
        c=read(p/'config.json')
        original=read(ref/'config.json')
        for k in ('train_dialogue_ids','test_dialogue_ids','model','pickle_sha256'):
            assert c[k]==original[k],k
        assert c['training']==dict(original['training'],train_ids=c['train_dialogue_ids'],
                                   test_ids=c['test_dialogue_ids'],output=c['training']['output'])
        assert c['model']['causal'] and c['model']['block_order']=='O2'
        assert c['distillation']['mode']==m and c['distillation']['class_weight']==(m=='weighted')
        assert c['parameter_count']==2608258+4626*(m!='baseline')
        h=read(p/'history.json')
        old=read(ref/'history.json')
        assert [r['epoch'] for r in h]==list(range(1,101))
        assert all(r['learning_rate']==o['learning_rate'] for r,o in zip(h,old))
        assert all(math.isfinite(r['train_loss']) and math.isfinite(r['weighted_f1']) for r in h)
        peak=max(h,key=lambda r:r['weighted_f1'])
        b=read(p/'best_test_metrics.json')
        assert b['epoch']==peak['epoch'] and b['weighted_f1']==peak['weighted_f1']
        v=read(p/'verify.json')
        assert v['reloaded'] and v['n']==1623 and read(p/'status.json')['state']=='complete'
        fixed=h[19]['weighted_f1']*100
        row=dict(mode=m,seed=s,epoch=peak['epoch'],wf1=peak['weighted_f1']*100,
                 acc=100*peak['accuracy'],macro=100*peak['macro_f1'],fixed=fixed,
                 last=100*h[-1]['weighted_f1'],**dict(zip(c['classes'],[100*x for x in peak['class_f1']])))
        if m=='baseline':
            print('O2',s,'matching WF1 epochs',sum(a['weighted_f1']==o['weighted_f1'] for a,o in zip(h,old)),
                  'max diff',max(abs(a['weighted_f1']-o['weighted_f1']) for a,o in zip(h,old)))
            prev=old
        elif m!='weighted':
            prev=read(root.parent/'o2_csskd/confirm/runs'/p.name/'history.json')
        else:
            prev=None
        row['old20_delta']=fixed-100*prev[19]['weighted_f1'] if prev else ''
        rows.append(row)
    g=rows[-3:]
    print(m,[(round(a['wf1'],4),a['epoch'],round(a['fixed'],4),a['old20_delta']) for a in g],
          'avg',*[round(stats.mean(a[k] for a in g),4) for k in ('wf1','acc','fixed')])
save('scores.csv',rows)
