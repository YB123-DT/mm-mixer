import hashlib,json,torch
from pathlib import Path
torch.set_num_threads(1)
root=Path.cwd()
base=root.parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(d):
    f=base/d/'iemocap.pt'
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['cache']==digest(f)
    data=torch.load(f,map_location='cpu',weights_only=True)
    return data,meta
bank,meta=read('O2_KDHigh_20261213/iemocap/T1_A1')
labels=[v[1] for v in bank.values()]
y=torch.cat(labels)
p=torch.cat([v[0] for v in bank.values()]).double()
mask=1-torch.nn.functional.one_hot(y,6)
mass=(p*mask).sum(1,True)
first=torch.zeros(len(y),dtype=torch.bool)
first[torch.tensor([0]+list(map(len,labels[:-1]))).cumsum(0)]=True
assert (~first).sum()==5690
targets={}
def tv(d):return d.abs().sum(1)/2
for mode,d in zip(('shuffle','single','cross'),('O2_HistFact_1217_shuffle','O2_ContextRival_1217','O2_CrossContext_1217')):
    data,m=read(d)
    assert m['teachers']==meta['teachers'] and list(data)==list(bank)
    assert torch.equal(y,torch.cat([v[1] for v in data.values()]))
    q=torch.cat([v[0] for v in data.values()]).double()
    assert torch.equal(q.gather(1,y[:,None]),p.gather(1,y[:,None]))
    r=q*mask
    targets[mode]=r/r.sum(1,True).clamp_min(1e-35)*mass-p*mask
budget=torch.stack([tv(d) for d in targets.values()]).amin(0)
budget[first|(budget<1e-7)]=0
# Uniform draw over feasible non-target vertices, independent of affect labels beyond y.
eligible=(mask.bool()&((mass-p)>=budget[:,None]))
assert eligible.any(1).all()
c=torch.multinomial(eligible.float(),1,generator=torch.Generator().manual_seed(42))
targets['random']=torch.zeros_like(p).scatter(1,c,mass)-p*mask
print('mean TV, active, >.01, >.1',budget[~first].mean().item(),*(int((budget>t).sum()) for t in (0,.01,.1)))
for mode,d in targets.items():
    a=budget/tv(d).clamp_min(1e-35)
    assert a.max()<=1+1e-8
    q=(p+d*a[:,None]).clamp_min(0).float()
    assert torch.equal(q[first],p[first].float()) and torch.equal(q.gather(1,y[:,None]),p.float().gather(1,y[:,None]))
    torch.testing.assert_close(q.sum(1),torch.ones(len(y)),atol=1e-6,rtol=0)
    diff=(tv(q-p)-budget).abs().max().item()
    assert diff<1e-7
    print(mode,diff,int(((q*mask).argmax(1)!=(p*mask).argmax(1)).sum()))
    dest=base/('O2_Match1219_'+mode)
    dest.mkdir()
    f=dest/'iemocap.pt'
    torch.save(dict(zip(bank,zip(q.split(list(map(len,labels))),labels))),f)
    (dest/'iemocap.json').write_text(json.dumps(dict(alpha=1.,temperature=1.,teachers=meta['teachers'],cache=digest(f),source=meta['cache'],control='matched_'+mode)))
print('verified')
