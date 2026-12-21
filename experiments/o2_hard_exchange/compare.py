from pathlib import Path
import numpy as np
def weighted_f1(y,p):
    matrix=np.bincount(6*y+p,minlength=36).reshape(6,6)
    support=matrix.sum(1)
    return np.average(2*matrix.diagonal()/(support+matrix.sum(0)).clip(min=1),weights=support)
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
a=np.load(private/'iemocap.npz')
y=a['y'].astype(int);l=a['lengths'];ix=np.r_[0,l.cumsum()[:-1]]
doc=np.repeat(np.arange(len(l)),l)
mask=np.eye(6,dtype=bool)[y]
hum=(iem(a['ids'],y)>0)&~mask
valid=hum.any(1);valid[ix]=False
assert valid.sum()==1121
root=Path('../mm_hard1221')
old=np.load('../mm_probe_1218/iemocap.npz')['p'][3:]
W=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
W=np.vstack([np.ones(len(l)),W])
def rival(p):return np.where(mask,-np.inf,p).argmax(1)
def match(f):
 r=np.load(Path('../mm_cross1221')/f)
 lookup=dict(zip(r['ids'],np.split(np.arange(len(y)),r['lengths'].cumsum()[:-1])))
 idx=np.concatenate([lookup[k.rsplit('_',1)[0]] for k in a['ids'][ix]])
 assert np.array_equal(r['y'][idx],y)
 s=r['s'][idx];key=10*y+rival(s)
 i,j=np.where(valid[:,None]&valid&(key[:,None]==key)&(doc[:,None]!=doc))
 take=np.abs(s[i]-s[j]).sum(1)<=.1
 return i[take],j[take]
def adv(p,i,j):
 c=rival(p)
 def tally(x):
    mat=np.bincount(doc[i]*len(l)+doc[j],weights=x,minlength=len(l)**2).reshape(len(l),-1)
    return (W@mat*W).sum(1)
 return 100*tally(hum[i,c[i]].astype(float)-hum[i,c[j]])/tally(np.ones(len(i)))
def show(x):return np.round([x[0],*np.percentile(x[1:],[2.5,97.5])],3)
for ref in ['cdcp_42','cdcp_0','cdcp_1','sdt_archive']:
 i,j=match('iemocap_'+ref+'.npz')
 print('reference',ref,len(i))
 for arm in ('KL','soft','hard'):
    runs=[];wf=[];hit=[]
    for k,seed in enumerate([0,1,42]):
        d=np.load(root/f'{arm}_{seed}.npz')
        p,s=d['p'],d['s']
        assert np.array_equal(d['y'],y)
        if arm=='KL':np.testing.assert_allclose(p,old[k],atol=3e-5)
        wf.append(100*weighted_f1(y,p.argmax(1)))
        hit.append(100*hum[valid,rival(p)[valid]].mean())
        runs.append(adv(p,i,j)-adv(s,i,j))
    x=np.mean(runs,0)
    if arm=='KL':base=x
    if ref=='cdcp_42':print(arm,'wf1',np.round(wf,3),round(np.mean(wf),3),round(np.std(wf,ddof=1),3),'direct hit',np.round(hit,3),round(np.mean(hit),3))
    print(arm,'gain',show(x),'vs KL',show(x-base))
