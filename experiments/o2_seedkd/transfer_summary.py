"""Signed deletion effects. The teacher ensemble is shared across student seeds."""
import csv
import json
from pathlib import Path
from statistics import mean

root=Path('results/o2_kd_transfer')
with (root/'summary.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['dataset','pct','group','removed','train_drop','test_drop','gap','test_full','test_without'])
    for ds in ('iemocap','meld','f1','f4'):
        data=json.loads((root/f'{ds}.json').read_text())
        for modality,without in zip('tav',('av','tv','ta')):
            stages={}
            for pct in ('10','20','40','60','100'):
                def metrics(key):
                    a,b=(key(data[split][pct]) for split in ('train','test'))
                    train=a['full']-a[without]
                    test=b['full']-b[without]
                    return [train,test,train-test,b['full'],b[without]]
                ens=metrics(lambda x:x['ensemble'])
                students=[metrics(lambda x:x['student'][i]) for i in range(3)]
                avg=list(map(mean,zip(*students)))
                stages[pct]=students
                for name,v in zip(('teachers_ensemble','students_mean','seed0','seed1','seed42'),[ens,avg,*students]):
                    writer.writerow([ds,pct,name,modality,*[round(z,6) for z in v]])
            for start in ('10','20'):
                print(ds,modality,start,'to 100', [round(b[2]-a[2],3) for a,b in zip(stages[start],stages['100'])])
