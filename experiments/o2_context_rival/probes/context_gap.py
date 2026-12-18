from pathlib import Path
import numpy as np
for ds in ['iemocap','meld','f4']:
 a=np.load(Path('../mm_probe_1218')/(ds+'.npz'))
 p,s,y,l=[a[k] for k in ['p','s','y','lengths']]
 doc=np.repeat(np.arange(len(l)),l)
 last={};b=[]
 for i in range(len(y)):
    key=doc[i],s[i]
    b.append(last.get(key,-1));last[key]=i
 b=np.array(b)
 single=np.load(Path('../mm_probe_1218')/(ds+'_single.npy'))
 w=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
 print(ds)
 for tag,m in [('shift',(b>=0)&(y!=y[b])),('stay',(b>=0)&(y==y[b]))]:
    cnt=np.bincount(doc[m],minlength=len(l))
    for name,label in [('correct',y),('old',y[b])]:
        if tag=='stay' and name=='old':continue
        def diff(z):
            hit=(z.argmax(2)[:,m]==label[m]).astype(float)
            return (hit[3:]-hit[:3]).mean(0)*100
        d=diff(p)-diff(single)
        ci=np.percentile((w@np.bincount(doc[m],weights=d,minlength=len(l)))/(w@cnt),[2.5,97.5])
        print(tag,name,'KD-CE single/full, interaction, CI',np.round([diff(single).mean(),diff(p).mean(),d.mean(),*ci],3))
 m=(b>=0)&(y!=y[b])
 idx=np.where(m)[0]
 # Continuous measure of relative support for prior emotion vs true current
 def margin(x):
    return x[:,idx,y[b[m]]]-x[:,idx,y[m]]
 lift=margin(p)-margin(single)
 print('old-minus-current probability change CE / KD / differences by seed',np.round(100*np.r_[lift[:3].mean(),lift[3:].mean(),(lift[3:]-lift[:3]).mean(1)],3))
 # diagnostic ablation: remove half the history contribution on every turn
 for tag,z in [('full',p),('half',.5*(p+single)),('single',single)]:
    t=z.argmax(2)
    def wf(x):
        c=z.shape[-1]
        cm=np.bincount(y*c+x,minlength=c*c).reshape(c,c)
        return 100*(cm.sum(1)*2*cm.diagonal()/(cm.sum(1)+cm.sum(0)).clip(1)).sum()/len(y)
    print(tag,'KD WF1 by seed / shift ACC / stay ACC',np.round([*[wf(x) for x in t[3:]],100*(t[3:,m]==y[m]).mean(),100*(t[3:,(b>=0)&~m]==y[(b>=0)&~m]).mean()],3))
 # Fixed causal gate uses only model predictions, no labels.
 prev=p[:,b].argmax(2)
 gate=(b>=0)&(p.argmax(2)==prev)&(single.argmax(2)!=prev)
 gated=np.where(gate[:,:,None],.5*(p+single),p)
 z=gated
 for name,sl in [('CE',slice(3)),('KD',slice(3,None))]:
    pred=z[sl].argmax(2)
    base=p[sl].argmax(2)
    print(name,'gate WF1 / delta, corrected, broken',np.round([*[wf(x) for x in pred],np.mean([wf(x)-wf(o) for x,o in zip(pred,base)]),((pred==y)&(base!=y)).sum(),((pred!=y)&(base==y)).sum()],3))
