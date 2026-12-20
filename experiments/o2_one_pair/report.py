import numpy as np
import json,sys
def class_f1(y,r):
    n=np.bincount(y)
    return 2*np.bincount(y[y==r],minlength=len(n))/(n+np.bincount(r,minlength=len(n)))

ds=sys.argv[1]
raw=np.load('../mm_probe_1218/'+ds+'.npz')
y=raw['y']
p=raw['p']
names={'iemocap':'Happy Sad Neutral Angry Excited Frustrated','meld':'Neutral Surprise Fear Sadness Joy Disgust Anger'}
print(ds,names[ds])
scores={}
for mode in ['ce','1','2','3','4','5']:
    if mode in ('ce','3'):
        pred=(p[:3] if mode=='ce' else p[3:]).argmax(-1)
    else:
        rows=[json.load(open(f'../mm_counts_private/{ds}_{mode}_{s}.json')) for s in [0,1,42]]
        assert all(np.array_equal(r['labels'],y) for r in rows)
        pred=np.array([r['predictions'] for r in rows])
    scores[mode]=np.array([100*class_f1(y,r) for r in pred])
    wf=scores[mode]@np.bincount(y)/len(y)
    print(mode,wf.round(3),round(wf.mean(),3),round(wf.std(ddof=1),3))
print('three minus one class F1', (scores['3']-scores['1']).mean(0).round(3))
