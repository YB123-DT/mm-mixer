import numpy as np,csv
views=['tav','ta','tv','av']
rows=[]
def group(f):
 d=np.load(f+'.npz')
 y=d['y']
 p=np.stack([d[v] for v in views],1)
 assert np.allclose(p.sum(2),1)
 c=p.argmax(2)==y[:,None]
 a=np.sort(p[:,0].argsort()[:,-2:],axis=1)
 ids=np.repeat(np.arange(len(d['lengths'])),d['lengths'])
 names=('H S N A E F' if f in ['s4','iemocap'] else 'N Su Fe S J D A' if f in ['dev','meld'] else 'H N S D A Fe Su').split()
 return {'-'.join(names[j] for j in k):(c[idx],ids[idx]) for k in np.unique(a,axis=0) if (idx:=(a==k).all(1)).any()},c
for ref,f in [('s4','iemocap'),('dev','meld'),('f1','f1'),('f4','f4')]:
 g,c=group(f);h,_=group(ref)
 def diff(c):
  return np.array([((~c[:,0,None]) & c).sum(0),(c[:,0,None] & ~c).sum(0)])
 print(f,len(c),c.sum(0),diff(c).T.tolist())
 out=np.zeros((2,4),int)
 for k,(v,i) in g.items():
  for fold in (range(5) if f==ref else [0]):
   train=v[i%5!=fold] if f==ref else h.get(k,(v[:0],))[0]
   test=v[i%5==fold] if f==ref else v
   b=train.sum(0).argmax() if len(train)>=30 else 0
   t=diff(test)[:,b]
   out[:,b]+=t
   rows.append([f,k,fold,len(train),views[b],len(test),*t])
   if b and f!=ref:print(k,len(train),views[b],train[:,b].sum()-train[:,0].sum(),len(test),*t)
 print('routed',out.tolist(),out[0].sum()-out[1].sum())
with open('audit.csv','w') as fp:
 w=csv.writer(fp,lineterminator="\n");w.writerow(['data','pair','fold','n_fit','view','n_eval','fix','harm']);w.writerows(rows)
