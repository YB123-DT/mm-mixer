"""Run at repository root. Pass a private teacher NPZ path as argv[1]."""
import sys
from pathlib import Path
import numpy as np
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
ref=np.load(private/'iemocap.npz')
data=np.load(sys.argv[1])
y=data['y']
np.testing.assert_array_equal(y,ref['y'])
np.testing.assert_allclose(data['seed42'],ref['tav'],atol=2e-6)
v=iem(ref['ids'],y)*(1-np.eye(6)[y])
assert (v.sum(1)>0).sum()==1139
valid=(v.sum(1)>0)&~data['first']
if '--both-correct' in sys.argv:
    valid&=(data['full'].argmax(1)==y)&(data['single'].argmax(1)==y)
h=v[valid]/v[valid].sum(1,keepdims=True)
doc=np.cumsum(data['first'])[valid]-1
w=np.random.default_rng(42).multinomial(31,np.ones(31)/31,3000)
def entropy(x):return -(np.log(x.clip(1e-30))*x).sum(1)
report={'n':len(h)}
for mode in ['full','single','shuffle']:
    p=data[mode][valid]*(1-np.eye(6)[y[valid]])
    p/=p.sum(1,keepdims=True)
    hit=100*(h[np.arange(len(h)),p.argmax(1)]>0)
    js=entropy((p+h)/2)-(entropy(h)+entropy(p))/2
    x=np.stack([hit,js],1)
    bt=w@np.stack([np.bincount(doc,weights=a,minlength=31) for a in (hit,js)],1)/(w@np.bincount(doc,minlength=31))[:,None]
    if mode=='full':base=bt
    report[mode]=dict(hit=hit.mean(),js=js.mean(),full_minus_view_ci=np.percentile(base-bt,[2.5,97.5],axis=0).T.tolist())
print(json.dumps(report,indent=2))
