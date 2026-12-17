from pathlib import Path
import torch,numpy as np,json
_,_,labels,first=torch.load('diag.pt',weights_only=True)['test']
groups=first.int().cumsum(0).numpy()-1
assert groups.max()==30
blocks=[]
for s in (0,1,42):
    for p in (Path('../O2_KDHigh_20261213/iemocap/T1_A1'),Path(str(s))):
        d=p/'runs'/f'iemocap_O2_seed{s}'
        a=json.loads((d/'best_test_predictions.json').read_text())
        np.testing.assert_array_equal(a['labels'],labels.numpy())
        conf=np.bincount(groups*36+labels.numpy()*6+np.array(a['predictions']),minlength=31*36).reshape(31,6,6)
        blocks.append(conf)
def wf(x):
    n=x.sum(-1)
    f=2*np.diagonal(x,axis1=-2,axis2=-1)/(n+x.sum(-2)).clip(1)
    return (n*f).sum(-1)/n.sum(-1)*100
blocks=np.stack(blocks,1)
idx=np.random.default_rng(42).multinomial(31,[1/31]*31,size=3000)
v=wf((idx@blocks.reshape(31,-1)).reshape(-1,3,2,6,6)).mean(1)
print(wf(blocks.sum(0)),np.percentile(v[:,0]-v[:,1],[2.5,97.5]))
