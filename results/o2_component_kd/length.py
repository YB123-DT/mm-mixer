import numpy as np,json,pickle
def wf(y,p):
 c=np.bincount(y*10+p,minlength=100).reshape(10,10); n=c.sum(1)
 return 100*(2*n*c.diagonal()/np.maximum(n+c.sum(0),1)).sum()/len(y)
for d in ['iemocap','meld']:
 ps=[]
 for s in [0,1,42]:
  for a in [f'O2_KDHigh_20261213/{d}/T1_A1',f'O2_KDAbl1219/{d}_no_l_{s}']:
   path=f'{a}/runs/{d}_O2_seed{s}/'
   cfg=json.load(open(path+'config.json'))
   if not ps:
    labels=pickle.load(open(cfg['training']['pickle'],'rb'),encoding='latin1')[2]
    ids=cfg['test_dialogue_ids']; l=np.array([len(labels[i]) for i in ids]); y=np.concatenate([labels[i] for i in ids]).astype(int)
   r=json.load(open(path+'best_test_predictions.json'))
   assert ids==cfg['test_dialogue_ids'] and np.array_equal(y,r['labels'])
   ps.append(np.array(r['predictions']))
 print(d,len(y),np.median(l))
 for idx in [l>0,l<=np.median(l),l>np.median(l)]:
  m=np.repeat(idx,l); scores=np.array([wf(y[m],p[m]) for p in ps]).reshape(3,2)
  print(idx.sum(),m.sum(),scores.mean(0),np.mean(scores[:,0]-scores[:,1]),scores[:,0]-scores[:,1])
