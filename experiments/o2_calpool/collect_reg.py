import csv,json,statistics as st
from pathlib import Path

def read(p):
    return json.loads(p.read_text())

rows=[]
for name in ('iemocap','meldB','f4'):
    for mode in ('linear','prior','poe'):
        scores=[]
        for seed in (0,1,42):
            folder=Path(f'{name}_{mode}_{seed}')
            if not (folder/'verified').exists():
                continue
            job=read(folder/'job.json')
            assert job['seed']==seed and job['targets']['method']==mode
            assert job['targets']['calibration']==read(Path(name+'_reg.json'))
            if name=='f4':
                r=read(folder/'metrics.json')
                assert r['selection']=='val_wf1'
                wf=r['test']['wf1']
                macro=st.mean(r['test']['class_f1'])
            else:
                d=folder/'runs'/f'{name.lower().replace("meldb","meld")}_O2_seed{seed}'
                r=read(d/'best_test_metrics.json')
                h=read(d/'history.json')
                assert len(h)==(100 if name=='iemocap' else 50)
                assert max(v['weighted_f1'] for v in h)==r['weighted_f1']
                wf,macro=100*r['weighted_f1'],100*r['macro_f1']
            rows.append([name,mode,seed,r['epoch'],wf,macro,job['targets']['cache']])
            scores.append(wf)
        if len(scores)==3:
            print(name,mode,*[round(v,4) for v in scores],round(st.mean(scores),5),round(st.stdev(scores),4))
print(len(rows),'verified')
if len(rows)==27:
    with open('reg_scores.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','mode','seed','epoch','wf1','macro','target_hash'])
        w.writerows(rows)
