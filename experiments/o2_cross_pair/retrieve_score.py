"""Run from repo root with private data. Shared dialogue multiplicities and pairs."""
import textwrap
from pathlib import Path
src=Path(__file__).with_name('score.py').read_text()
prefix,body=src.split("for ds in ['iemocap','f4']:")
exec(prefix)
def interval(x):
    return [round(x[0],3),*np.round(np.percentile(x[1:],[2.5,97.5]),3)]
stable=[]
for ds in ('iemocap','f4'):
    exec(textwrap.dedent(body.split('    for name,m in pool.items():')[0]))
    z=np.load('../mm_decode1222/label/'+ds+'.npz')
    q=np.load('../mm_retrieve1222/'+ds+'/retrieved.npz')
    for r in (q,z):np.testing.assert_array_equal(r['y'],y)
    full,single=z['out'][:,:,1]
    methods={'reply':single,**dict(zip(q['choices'],q['out'])),'full':full}
    eligible=np.arange(len(y))-first[doc]>5
    np.testing.assert_array_equal(q['out'][:,~eligible],np.tile(full[~eligible],(4,1,1)))
    ww=np.vstack([np.ones(D),W])
    def wf(p,idx):
        c=mask.shape[1]
        f=np.bincount(doc[idx]*c*c+y[idx]*c+p[idx].argmax(1),minlength=D*c*c)
        cm=(ww@f.reshape(D,-1)).reshape(-1,c,c)
        n=cm.sum(2)
        return 100*(2*n*cm.diagonal(axis1=1,axis2=2)/np.maximum(1,n+cm.sum(1))).sum(1)/n.sum(1)
    for scope,keep in [('table4',use),('choice',use&eligible)]:
        i,j=pairs(pool['cdcp']['42'][1],keep)
        if scope=='table4':assert len(i)==(7498 if ds=='iemocap' else 70038)
        idx=np.unique(i)
        def boot(v):
            m=np.bincount(doc[i]*D+doc[j],weights=v,minlength=D*D).reshape(D,D)
            return (ww@m*ww).sum(1)
        den=boot(np.ones(len(i)))
        assert den.min()>0
        stats={}
        for name,pred in methods.items():
            r=rival(pred)
            a=100*boot(human[i,r[i]].astype(float)-human[i,r[j]])/den
            stats[name]=[wf(pred,np.flatnonzero(eligible) if scope=='choice' else np.arange(len(y))),wf(pred,idx),a]
        for name,(w,m,a) in stats.items():
            results.append([ds,scope,name,len(idx),len(i),round(w[0],3),round(m[0],3),round(a[0],3),*interval(a-stats['reply'][2])])
            for ref in ('recent','random','full'):
                if name==ref:continue
                contrasts.append([ds,scope,name,ref,*interval(w-stats[ref][0]),*interval(m-stats[ref][1]),*interval(a-stats[ref][2])])
    for alt in ('emotion','full'):
        ok=use&eligible&(methods['recent'].argmax(1)==y)&(methods[alt].argmax(1)==y)
        i,j=pairs(pool['cdcp']['42'][1],ok)
        den=boot(np.ones(len(i)))
        def fixed(name):
            r=rival(methods[name])
            return 100*boot(human[i,r[i]].astype(float)-human[i,r[j]])/np.where(den>0,den,np.nan)
        a,b=fixed('recent'),fixed(alt)
        print(ds,alt,round((a[0]-b[0])*len(i)/100),len(i))
        stable.append([ds,alt,len(np.unique(i)),len(i),round(a[0],3),round(b[0],3),*interval((a-b)[den>0])])
    print(ds,eligible.sum(),q['tokens'][:,eligible].mean(1))
for file,head,rows in [('retrieval','dataset scope policy matched_n pairs WF1 matched_WF1 A gain_vs_reply lo hi',results),('retrieval_deltas','dataset scope policy reference dWF1 lo_w hi_w dMatchedWF1 lo_m hi_m dA lo_a hi_a',contrasts)]:
    with open(dest/(file+'.csv'),'w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(head.split());writer.writerows(rows)

with open(dest/'retrieval_fixed.csv','w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('dataset comparator turns pairs recent_A comparator_A diff lo hi'.split())
    writer.writerows(stable)
