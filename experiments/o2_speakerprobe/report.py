import csv,itertools
from pathlib import Path
import numpy as np
root=Path('results/o2_speakerprobe')
data=list(csv.DictReader((root/'probe.csv').open()))
assert len(data)==648
table={(r['layer'],r['mode'],r['speaker'],int(r['fold']),int(r['seed'])):r for r in data}
assert len(table)==len(data)
def matrix(layer,mode,sp,key='delta'):
    return np.array([[float(table[layer,mode,sp,i,s][key]) for s in (0,1,42)] for i in (1,2,3,4)])
rows=[]
for layer,suffix in itertools.product(('1','2','both'),('','_norm')):
    for mode,ctrl in [('self',None),('dialogue',None),('recent',None),('self','dialogue'),('self','recent')]:
        def diff(sp):
            x=matrix(layer,mode+suffix,sp)
            if ctrl:
                x-=matrix(layer,ctrl+suffix,sp)
            return x
        mat=diff('all')
        by=mat.mean(1)
        speakers=np.concatenate([diff(s).mean(1) for s in ['0','1']])
        stats={k:int(matrix(layer,mode+suffix,'all',k).sum()) for k in ('flips','fixed','broken')} if not ctrl else {}
        assert matrix(layer,mode+suffix,'all','n').sum()==5810*3
        rows.append(dict(layer=layer,mode=mode+suffix,against=ctrl+suffix if ctrl else 'O2',delta=mat.mean(),
                         positive_sessions=int((by>0).sum()),positive_speakers=int((speakers>0).sum()),
                         positive_runs=int((mat>0).sum()),**{f'session_{i+1}':v for i,v in enumerate(by)},**stats))
        print(layer,mode+suffix,ctrl,round(mat.mean(),3),by.round(3),sum(speakers>0),stats)
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
