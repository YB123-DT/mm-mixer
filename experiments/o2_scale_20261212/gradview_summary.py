import csv
import json
from pathlib import Path
import numpy as np

root=Path('results/o2_scale_20261212')
runs=json.loads((root/'gradview.json').read_text())['runs']
assert len(runs)==6
rows=[]
for r in runs:
    for name in r['grads'][0]:
        g=np.array([b[name]['gram'] for b in r['grads']])
        n=np.sqrt(g.diagonal(axis1=1,axis2=2))
        assert (n>0).all()
        cos=g/(n[:,:,None]*n[:,None,:])
        pair=cos[:,[0,0,1],[1,2,2]]
        values=np.r_[pair.mean(0),(pair<0).mean(0),(g.sum(2)<0).mean(0),
                     (n/n.sum(1,keepdims=True)).mean(0),(g.sum((1,2))/g.trace(axis1=1,axis2=2)).mean()]
        rows.append([r['ds'],r['seed'],name,len(g),*values])
with (root/'gradient.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['dataset','seed','group','batches','cosTA','cosTV','cosAV','negTA','negTV','negAV','oppT','oppA','oppV','shareT','shareA','shareV','ratio'])
    w.writerows(rows)
for ds in ['iemocap','meld']:
    print(ds)
    for layer in ['M1','L1','D1','M2','L2','D2']:
        a=np.array([row[4:] for row in rows if row[0]==ds and row[2]==layer])
        print(layer,np.round(a.mean(0),3))
    for key in 'TAV':
        a=[]
        for r in runs:
            if r['ds']==ds:
                v=r['views'][key]
                a.append([v['r2']]+[v[q]['wf1']-r['views']['full']['wf1'] for q in ('zero','mean','ridge')])
        print(key,np.round(np.mean(a,0),3),np.round(np.array(a)[:,-1],3))
print(max(x['relative_error'] for r in runs for b in r['grads'] for x in b.values()))
