"""Aggregate by held session, then seed; compare each speaker to their seen condition."""
import csv,json,sys,itertools
from pathlib import Path
import numpy as np
root=Path('results/o2_edgecv')
def read(p):return json.loads(p.read_text())
def write(file,rows):
    with (root/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
folds=range(1,5)
seeds=[0,1,42]
edges=['A->T','V->T','T->A','V->A','T->V','A->V']
modes=['baseline'] if '--initial' in sys.argv else ['baseline','agree']
summary=[]
pairs=[]
for mode in modes:
    data=list(csv.DictReader((root/(mode+'.csv')).open()))
    assert len(data)==2592
    table={}
    for r in data:
        f,s,d=int(r['fold']),int(r['seed']),int(r['session'])
        assert (f==d)==(r['split']=='dev') and r['mode']==mode
        key=(f,s,d,r['speaker'],r['layer'],r['edge'])
        assert key not in table and int(r['n'])>0
        table[key]=float(r['gain'])
    for layer,edge in itertools.product(['both','1','2'],edges):
        def measure(sp):
            a=np.array([[[table[f,s,d,sp,layer,edge] for f in folds] for s in seeds] for d in folds])
            held=np.stack([a[i,:,i] for i in range(4)])
            seen=(a.sum(-1)-held)/3
            train_same_model=(a.sum(0).T-held)/3
            return seen,held,train_same_model
        seen,held,train=measure('all')
        assert abs(seen.mean()-train.mean())<1e-8
        for sp in ('0','1','all'):
            a,b,c=measure(sp)
            for i in range(4):
                pairs.append(dict(mode=mode,layer=layer,edge=edge,session=i+1,speaker=sp,
                    seen=a[i].mean(),held=b[i].mean(),other_train=c[i].mean(),held_seeds_positive=int((b[i]>0).sum())))
        u,v=seen.mean(1),held.mean(1)
        speaker=np.vstack([np.stack([a.mean(1),b.mean(1)],1) for a,b,_ in map(measure,('0','1'))])
        r=dict(mode=mode,layer=layer,edge=edge,seen=u.mean(),held=v.mean(),gap=(v-u).mean(),
               session_reversals=int(((u>0)&(v<0)).sum()),speaker_reversals=int(((speaker[:,0]>0)&(speaker[:,1]<0)).sum()),
               positive_sessions=int((v>0).sum()),positive_seeds=int((held>0).sum()),
               **{f'held_{i+1}':v[i] for i in range(4)})
        summary.append(r)
        print(mode,layer,edge,*[round(float(x),3) for x in list(r.values())[3:]])
write('edges.csv',summary)
write('sessions.csv',pairs)
if (root/'both_audio.csv').exists():
    together=list(csv.DictReader((root/'both_audio.csv').open()))
    assert len(together)==432
    for layer in ('both','1','2'):
        print('A->TV jointly',layer,[np.mean([float(r['gain']) for r in together if r['split']==split and r['speaker']=='all' and r['layer']==layer]) for split in ('train','dev')])
