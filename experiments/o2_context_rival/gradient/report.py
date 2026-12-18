from pathlib import Path
import json,csv
import numpy as np
def read(p):return json.loads(p.read_text())
rows=[];epochs=[]
for ds in ('iemocap','meld','f4'):
 for seed in (0,1,42):
    for mode in ('kd','proj'):
        path=Path(f'{ds}_{mode}_{seed}')
        if not (path/'verified').exists():continue
        trace=np.array([json.loads(l) for l in (path/'trace.jsonl').read_text().splitlines()])
        if ds=='f4':
            m=read(path/'metrics.json')
            wf=m['test']['wf1'];ep=m['epoch']
            ref=read(Path('../O2_M3ED_20261213/f4')/f'kd_{seed}/metrics.json')['test']['wf1']
        else:
            suffix=Path('runs')/f'{ds}_O2_seed{seed}'/'best_test_metrics.json'
            m=read(path/suffix)
            wf=100*m['weighted_f1'];ep=m['epoch']
            ref=100*read(Path('../O2_KDHigh_20261213')/ds/'T1_A1'/suffix)['weighted_f1']
        rows.append([ds,seed,mode,ep,wf,ref])
        for i,(n,r,c,other,t,tc,b,bc,e,rem) in enumerate(trace,1):
            epochs.append([ds,seed,mode,i,int(n),100*r/n,100*c/n,100*(r-c+other)/n,100*other/n,100*tc/t,100*bc/b,100*rem/e])
for file,header,data in [('scores','dataset seed mode epoch wf1 archive',rows),('trace','dataset seed mode epoch n reverse conflict reverse_only conflict_only conflict_teacher_correct conflict_both_correct removed_energy',epochs)]:
 with open(file+'.csv','w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(data)
for ds in ('iemocap','meld','f4'):
 a=[r for r in rows if r[0]==ds]
 if len(a)!=6:continue
 scores=np.array([r[4] for r in a]).reshape(3,2)
 print(ds,scores.round(4),scores.mean(0),scores.std(0,ddof=1))
 print('archived drift',np.array([r[4]-r[5] for r in a if r[2]=='kd']))
 for i in [1,5,10,20,50,100]:
    z=[r[5:] for r in epochs if r[0]==ds and r[2]=='kd' and r[3]==i]
    if z:print(i,np.mean(z,axis=0).round(2))
