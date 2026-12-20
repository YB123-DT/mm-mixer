"""Frozen train-cache screen, no O2 updates. CPU only."""
import hashlib,json,numpy as np,torch
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from scipy.special import softmax
torch.set_num_threads(1)
load=lambda f:torch.load(f,weights_only=False,map_location='cpu')
def get(ds):
    ie=ds=='iemocap'
    root=Path('../O2_KDStage_20261214' if ie else '../O2_KDStageCross_20261214')
    pre='' if ie else ds+'_'
    audit=json.loads((root/(pre+'audit.json')).read_text())
    b=load('../O2_Support_20261215/'+ds+'.bundle') if ds!='meld' else None
    stages=[]
    for pct in [10,20,40,60,100]:
        e=str(pct if ie else pct//2)
        path=root/(pre+'logits'+e+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==audit[e]['logits_sha256']
        raw=load(path)
        labels=load(root/((pre or 'kd')+e+'.pt'))
        if not stages:
            keys=b['keys'] if b else list(raw)
            lens=[len(labels[k][1]) for k in keys]
            y=torch.cat([labels[k][1] for k in keys])
            if b:assert torch.equal(y,b['y']) and list(b['lengths'])==lens
        assert set(raw)==set(labels)==set(keys)
        assert torch.equal(y,torch.cat([labels[k][1] for k in keys]))
        z=torch.cat([raw[k][0] if ie else raw[k] for k in keys],1)
        torch.testing.assert_close(z.softmax(-1).mean(0),torch.cat([labels[k][0] for k in keys]))
        stages.append(z.double().numpy())
    return np.stack(stages,1),y.numpy(),np.repeat(np.arange(len(keys)),lens),b

def score(features,target,g):
    pred=np.zeros((len(features),len(g)))
    for tr,te in GroupKFold(5).split(g,groups=g):
        for j,x in enumerate(features):
            m=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=20,max_features=1.,random_state=42,n_jobs=2)
            pred[j,te]=m.fit(x[tr],target[tr]).predict(x[te])
    return np.array([[roc_auc_score(target,p),np.mean((target-p)**2)] for p in pred])
if __name__=="__main__":
    for ds in ['iemocap','meld','f4']:
        z,y,g,b=get(ds)
        n=len(y);i=np.arange(n);c=z.shape[-1]
        gold=np.eye(c)[y]
        p=softmax(z,-1)
        r=softmax(np.where(gold,-np.inf,z),-1)
        top=r.argmax(-1)
        for k,s in enumerate([0,1,42]):
            a=top[k,-1]
            trail=top[k,:-1]
            hits=(trail==a)
            persist=hits.mean(0)
            peers=np.delete(top[:,-1],k,axis=0)
            targets={'both':(peers==a).all(0)}
            if b:
                h=b['h'].numpy()
                targets['human']=h[i,a]>0
            base=np.c_[gold,np.eye(c)[a],p[k,-1],r[k,-1],p[k,-1,i,y],r[k,-1,i,a],z[k,-1]-z[k,-1].mean(1,keepdims=True)]
            avg=np.c_[base,p[k,:-1].mean(0),r[k,:-1].mean(0)]
            counts=np.c_[avg,np.eye(c)[trail].mean(0),persist]
            seq=np.c_[counts,hits.T,(np.diff(top[k],axis=0)!=0).mean(0),r[k,:-1][:,i,a].T]
            for name,t in targets.items():
                valid=np.ones(n,bool) if name=='both' else b['valid'].numpy().astype(bool)&((h*(1-gold)).sum(1)>0)
                q=score([x[valid] for x in (base,avg,counts,seq)],t[valid],g[valid])
                print(ds,s,name,valid.sum(),t[valid].mean().round(4),*q.round(6).ravel(),flush=True)
