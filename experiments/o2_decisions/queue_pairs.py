"""Build a contrastive review queue using primary annotations and predictions only."""
import numpy as np
import csv
import argparse

def queue(y,doc,p,s,first,budget,policy='exchange'):
    if budget<=0: raise ValueError("budget must be positive")
    n=len(y)
    assert p.shape==s.shape and n==len(doc)==len(p)
    assert np.allclose(p.sum(1),1,atol=3e-5) and np.allclose(s.sum(1),1,atol=3e-5)
    mask=np.eye(p.shape[1],dtype=bool)[y]
    a=np.where(mask,-np.inf,p).argmax(1)
    b=np.where(mask,-np.inf,s).argmax(1)
    key=y*p.shape[1]+b
    key[first]=-1
    edges=[]
    for k in np.unique(key[key>=0]):
        ids=np.flatnonzero(key==k)
        i,j=np.triu_indices(len(ids),1)
        i,j=ids[i],ids[j]
        ok=(doc[i]!=doc[j])&(a[i]!=a[j])
        i,j=i[ok],j[ok]
        ok=np.abs(s[i]-s[j]).sum(1)<=.1
        edges.append((i[ok],j[ok]))
    if not edges:return []
    i,j=map(np.concatenate,zip(*edges))
    if policy=='exchange':
        score=(p[i,a[i]]-p[i,a[j]]+p[j,a[j]]-p[j,a[i]])/2
    elif policy=='entropy':
        h=-(p*np.log(p.clip(1e-15))).sum(1)
        score=h[i]+h[j]
    elif policy=='confidence':
        score=p[i,a[i]]+p[j,a[j]]
    elif policy.startswith('random'):
        score=np.random.default_rng(int(policy[6:])).random(len(i))
    else:raise ValueError(policy)
    used=set()
    out=[]
    for t in np.argsort(-score):
        l,r=i[t],j[t]
        if l in used or r in used:continue
        used.update((l,r))
        out.append((l,r,y[l],b[l],a[l],a[r],score[t]))
        if len(out)>=budget:break
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--budget',type=int,default=50)
    args=ap.parse_args()
    data=np.load(args.input)
    lengths=data['lengths']
    pairs=queue(data['y'],np.repeat(np.arange(len(lengths)),lengths),data['p'],data['s'],
                np.r_[0,lengths.cumsum()[:-1]],args.budget)
    with open(args.output,'w') as f:
        w=csv.writer(f)
        ids=data['ids'] if 'ids' in data else np.arange(len(lengths))
        doc=np.repeat(np.arange(len(lengths)),lengths)
        turn=np.arange(len(doc))-np.repeat(lengths.cumsum()-lengths,lengths)+1
        w.writerow('left_dialogue left_turn right_dialogue right_turn primary isolated_rival left_rival right_rival score'.split())
        for i,j,*meta in pairs:
            w.writerow([ids[doc[i]],turn[i],ids[doc[j]],turn[j],*meta])
