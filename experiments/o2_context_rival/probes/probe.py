import numpy as np
from itertools import permutations
from pathlib import Path
for ds in ['iemocap','meld','f4']:
 a=np.load(Path('../mm_probe_1218')/(ds+'.npz'))
 p,s,y,l,v=[a[k] for k in ['p','s','y','lengths','views']]
 p=p.astype(float)
 t,u=p[:3],p[3:]
 q=t.mean(0)
 doc=np.repeat(np.arange(len(l)),l)
 n,c=q.shape
 eye=np.eye(c)[y]
 err=u.argmax(2)!=y
 mis=(u-eye).argmax(2)!=(q-eye).argmax(1)
 print(ds,'A mismatch / errors',mis[err].sum(),err.sum(),'teacher right on mismatch errors',((q.argmax(1)==y)&mis&err).sum())
 # B: same teacher predictions but different response to removing an input.
 tv=abs(t-q).sum(2)/2
 sens=abs(v[:,:,1:]-t[:,:,None,:]).sum(3)/2
 top=sens.argmax(2)
 diff=(top!=top[:1]).any(0)
 keep=(tv.max(0)<.05)&(t.argmax(2)==q.argmax(1)).all(0)&(sens.max(2).min(0)>.1)
 print('B disagree / eligible',sum(keep&diff),sum(keep))
 # Compare student error rates standardized by class of mean prediction and confidence bin.
 gaps=[];weights=[]
 for k in np.unique(q.argmax(1)):
    for h in range(20):
        m=keep&(q.argmax(1)==k)&((q.max(1)*20).astype(int)==h)
        w=min(sum(m&diff),sum(m&~diff))
        if w:
            weights.append(w)
            gaps.append(err[:,m&diff].mean()-err[:,m&~diff].mean())
 print('B overlap per group, adjusted error gap pp',sum(weights),round(100*np.average(gaps,weights=weights),3) if weights else None)
 last={};same=[]
 for i in range(n):
    key=(doc[i],s[i]);same.append(last.get(key,-1));last[key]=i
 for name,prev in [('adjacent',np.arange(n)-1),('speaker',np.array(same))]:
    r=np.where((prev>=0)&(doc==doc[prev]))[0];b=prev[r]
    outer=lambda x,z:x[:,:,None]*z[:,None,:]
    base=outer(q[b],q[r])
    true=outer(eye[b],eye[r])
    js=np.stack([np.einsum('kni,knj->nij',t[:,b],t[list(perm)][:,r])/3 for perm in permutations(range(3))])
    np.testing.assert_allclose(js.mean(0),base)
    np.testing.assert_allclose(js[0].sum(1),q[r],atol=1e-6)
    np.testing.assert_allclose(js[0].sum(2),q[b],atol=1e-6)
    loss=lambda z:((z-true)**2).sum((-1,-2))
    cost=loss(js)
    delta=loss(base)-cost[0]
    w=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
    cnt=np.bincount(doc[r],minlength=len(l))
    def ci(x):
        return np.round([x.mean(),*np.percentile((w@np.bincount(doc[r],weights=x,minlength=len(l)))/(w@cnt),[2.5,97.5])],6)
    print('C',name,len(r),'mean TV',round(abs(js[0]-base).sum((1,2)).mean()/2,5),'Brier improvement over product',ci(delta),'vs shuffled',ci(cost[1:].mean(0)-cost[0]))
    shift=y[r]!=y[b]
    print(' shift / stable gains',np.round([delta[shift].mean(),delta[~shift].mean()],6))
    # Oracle previous label, diagnostic only.
    row=js[0,np.arange(len(r)),y[b]]
    cond=row/row.sum(1,keepdims=True)
    print(' oracle previous label net correct',sum(cond.argmax(1)==y[r])-sum(q[r].argmax(1)==y[r]))
    # Match the teacher joint's total diagonal mass using the product's
    # projected diagonal direction. Clip to nonnegative entries.
    d=js[0]-base
    e=np.eye(c)
    a0=q[b];a1=q[r]
    diag=lambda z:np.trace(z,axis1=1,axis2=2)
    direction=base*(e-a1[:,:,None]-a0[:,None,:]+diag(base)[:,None,None])
    step=diag(d)/np.maximum(diag(direction),1e-18)
    step=np.where(diag(direction)<1e-14,0,step)
    move=step[:,None,None]*direction
    scale=np.minimum(1,np.min(np.where(move<0,base/np.maximum(-move,1e-30),np.inf),axis=(1,2)))
    control=base+scale[:,None,None]*move
    assert control.min()>-1e-8
    np.testing.assert_allclose(control.sum(1),base.sum(1),atol=1e-6)
    np.testing.assert_allclose(control.sum(2),base.sum(2),atol=1e-6)
    print(' diagonal direction clipped share',round(np.mean(scale<.999),3),'vs diagonal',ci(loss(control)-cost[0]),'mean extra same mass',round(diag(d).mean(),6))
    # Leave one dialogue out to estimate a constant persistence coefficient.
    dd=doc[r]
    def other(x):return x.sum()-np.bincount(dd,weights=x)[dd]
    coef=other(diag(d))/other(diag(direction))
    fixed=base+coef[:,None,None]*direction
    assert fixed.min()>-1e-8
    print(' adaptive diagonal vs constant',ci(loss(fixed)-loss(control)))
    # Student decision probe: reweight current teachers by the student's
    # previous prediction divided by previous ensemble probability.
    # No ground-truth history. Diagnostic uses teacher inference.
    def decode(z):
        ratio=u[:,b]/np.maximum(a0,1e-12)
        return (np.einsum('knc,ncd->knd',ratio,z).argmax(-1)==y[r]).mean(0)
    print(' student previous distribution -> teacher current ACC delta pp',ci(100*(decode(js[0])-decode(base))))
