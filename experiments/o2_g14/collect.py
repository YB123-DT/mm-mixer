import csv,json,statistics
from pathlib import Path
def read(p):return json.loads(p.read_text())
rows=[]
for ds in ('iemocap','meld','f4'):
    for mode in ('G0','G1','G2','G3','G4'):
        for seed in (0,1,42):
            d=Path(f'{ds}_{mode}_{seed}')
            if mode!='G0':
                if not (d/'result.json').exists():continue
                info=read(d/'result.json')
                history=[json.loads(x) for x in (d/'log').read_text().splitlines() if x.startswith('{')]
                assert len(history)==(100 if ds=='iemocap' else 50)
                best=max(history,key=lambda r:r['wf1'])
                assert best['epoch']==info['epoch'] and best['wf1']==info['selection']
                assert (d/'best.pt').exists()
                ep,wf,cls=info['epoch'],info['wf1'],info['classes']
                assert abs(info['macro']-statistics.mean(cls))<1e-6
                val=best['wf1']
            elif ds=='f4':
                info=read(Path(f'../O2_M3ED_20261213/f4/kd_{seed}/metrics.json'))
                ep,wf,cls=info['epoch'],info['test']['wf1'],info['test']['class_f1']
                val=info['val'][ep-1]['wf1']
                assert val==max(v['wf1'] for v in info['val'])
            else:
                d=Path(f'../O2_KDHigh_20261213/{ds}/T1_A1/runs/{ds}_O2_seed{seed}')
                info=read(d/'best_test_metrics.json')
                ep,wf,cls=info['epoch'],100*info['weighted_f1'],[100*x for x in info['class_f1']]
                val=wf
                assert abs(info['macro_f1']*100-statistics.mean(cls))<1e-6
            rows.append([ds,mode,seed,ep,val,wf,statistics.mean(cls),cls[5] if ds=='f4' else '',*cls])
with open('scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('dataset mode seed epoch selection_wf1 wf1 macro fear_f4 f1_0 f1_1 f1_2 f1_3 f1_4 f1_5 f1_6'.split())
    for row in rows:w.writerow(row+['']*(15-len(row)))
print(len(rows),'of 45')
