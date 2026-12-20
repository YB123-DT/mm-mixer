"""Held-out matching. Two peers define pairs. Focal teacher judges."""
import os,sys,torch,numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.special import softmax
ds=sys.argv[1]
ie=ds=='iemocap'
root=Path.cwd().parent/('O2_KDStage_20261214' if ie else 'O2_KDStageCross_20261214')
os.chdir(root)
sys.path[:0]=[str(root),str(root/'code')]
torch.set_num_threads(2)
if ie:
    from experiments.o2_seedkd.folds import build,kd,cfg
    batches=list(kd.loader(cfg,'test'))
    for b in batches:b['y']=b['labels']
else:
    from experiments.o2_seedkd import cross_stage as cs
    batches=[b for _,b in cs.batches(cs.dataset(ds,'test')[0],'cpu')]
lens=torch.cat([b['umask'].sum(1) for b in batches]).numpy()
doc=np.repeat(np.arange(len(lens)),lens)
y=torch.cat([b['y'][b['umask']] for b in batches]).numpy()
@torch.no_grad()
def run(seed,pct):
    net=build() if ie else cs.model(ds)
    path=Path('teacher_'+str(seed))/('final.pt' if pct==100 else f'epoch{pct}.pt') if ie else Path(f'{ds}_0_{seed}')/f'{pct//2}.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    net.eval()
    def f(b):return net(b)['logits'] if ie else cs.forward(net,b)
    z=[];solo=[]
    for b in batches:
        m=b['umask']
        z.append(f(b)[m])
        if pct==100:solo.append(f({k:b[k][m].unsqueeze(1) for k in ('t','a','v','qmask','umask')})[:,0])
    if solo:
        z.append(torch.cat(solo))
    return torch.cat(z).double().numpy()
rows=[]
for s in [0,1,42]:
    a=[run(s,e) for e in (10,20,40,60,100)]
    rows.append(np.stack(a[:-1]+list(np.split(a[-1],2))))
p=softmax(np.stack(rows),-1)
start=np.r_[True,np.diff(doc)!=0]
np.testing.assert_allclose(p[:,4,start],p[:,5,start],atol=3e-5)
def rival(q):return np.where(np.eye(q.shape[-1])[y],-1,q).argmax(-1)
for k,s in enumerate([0,1,42]):
    ref=np.delete(p,k,0).mean(0)
    r=rival(ref[4])
    a=rival(ref[5])
    stable=(rival(ref[:4])==r).sum(0)
    judge=rival(p[k])
    vals=[]
    for key in np.unique(10*y+a):
        ids=np.flatnonzero((10*y+a==key)&~start)
        i,j=np.where(cdist(ref[5,ids],ref[5,ids],'cityblock')<=.1)
        l,h=ids[i],ids[j]
        different=doc[l]!=doc[h]
        vals.extend(zip(l[different],h[different]))
    l,h=np.array(vals).T
    for name,m in [('low',stable[l]<=1),('high',stable[l]>=3)]:
        if "--symmetric" in sys.argv: m=m&(stable[h]<=1 if name=="low" else stable[h]>=3)&(r[l]!=r[h])
        def advantage(q):return (q[l]==r[l]).astype(float)-(q[l]==r[h])
        print(ds,s,name,m.sum(),len(np.unique(l[m])),*[round(v[m].mean(),5) for v in (advantage(judge[4]),advantage(judge[5]),advantage(judge[4])-advantage(judge[5]))],flush=True)
