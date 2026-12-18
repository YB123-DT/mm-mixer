import torch,json,hashlib,shutil
from pathlib import Path
torch.set_num_threads(1)
old=Path('../O2_ContextRival_1217')
def load(f):return torch.load(f,map_location='cpu',weights_only=False)
b=load('../O2_Support_20261215/iemocap.bundle')
bank=load('../O2_KDHigh_20261213/iemocap/T1_A1/iemocap.pt')
p,s,y,f=load(old/'diag.pt')['train']
labels=[v[1] for v in bank.values()]
q=torch.cat([v[0] for v in bank.values()])
assert list(bank)==b['keys'] and torch.equal(y,b['y']) and torch.equal(y,torch.cat(labels))
torch.testing.assert_close(q,p.mean(0),atol=2e-6,rtol=1e-5)
torch.testing.assert_close(q,b['p'].mean(1),atol=2e-6,rtol=1e-5)
mask=torch.nn.functional.one_hot(y,6)
h=b['h']*(1-mask)
r=(q-mask).argsort(1,descending=True)[:,:5]
j=r[:,0]
i=torch.arange(len(y))
hit=h[i,j]>0
eligible=b['valid']&~f&(h.sum(1)>0)
agree=((p-mask).argmax(2)==j).all(0)
prior=(s.mean(0)-mask).argmax(1)
lost=eligible&~hit&(h[i,prior]>0)
use=eligible&~hit
print('eligible missed consensus_missed history_lost',*[int(a.sum()) for a in [eligible,use,use&agree,lost]])
for mode in ['human','placebo','restore']:
    rows=i[lost if mode=='restore' else use]
    top=j[rows]
    if mode=='restore': other=prior[rows]
    else:
        choices=h[rows].gather(1,r[rows])
        rank=choices.argmax(1)
        if mode=='placebo':
            g=torch.Generator().manual_seed(42)
            for k in (6*y[rows]+top).unique():
                pos=torch.where(6*y[rows]+top==k)[0]
                rank[pos]=rank[pos[torch.randperm(len(pos),generator=g)]]
        other=r[rows,rank]
    z=q.clone()
    z[rows,top],z[rows,other]=q[rows,other],q[rows,top]
    assert torch.equal(z.sort(1).values,q.sort(1).values) and torch.equal(z[i,y],q[i,y])
    print(mode,len(rows),int((h[rows,other]>0).sum()),(z-q).abs().sum().item()/2)
    dst=Path('../O2_RivalSwap_1218_'+mode)
    dst.mkdir()
    torch.save(dict(zip(bank,zip(z.split(list(map(len,labels))),labels))),dst/'iemocap.pt')
    m=json.loads((old/'iemocap.json').read_text())
    m.update(control=mode,cache=hashlib.sha256((dst/'iemocap.pt').read_bytes()).hexdigest())
    (dst/'iemocap.json').write_text(json.dumps(m))
    shutil.copy(old/'run.py',dst)
    for name in ['env.sh','train.sh']:
        t=(old/name).read_text().replace('GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4','GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e').replace('-i 2 ','-i 7 ')
        (dst/name).write_text(t)
    (dst/'prep.log').write_text('verified\n')
