"""Run inside a fresh sibling of O2_ContextRival_1217."""
import random
import numpy as np
from pathlib import Path
import sys
sys.argv=['prepare.py','audit']
exec(Path('run.py').read_text().split('data={}')[0])
prev=root.parent/'O2_ContextRival_1217'
data=torch.load(prev/'diag.pt',weights_only=True)
for m in models:m.cuda().eval()
report={}
for split,(full,single,y,first) in data.items():
    rng=random.Random(42)
    dialogs={}
    for b in kd.loader(cfg,split):
        for i,key in enumerate(b['dialogue_ids']):
            dialogs[key]={k:b[k][i,b['umask'][i]] for k in fields+['labels']}
    assert torch.equal(torch.cat([x['labels'] for x in dialogs.values()]),y)
    speakers={k:x['qmask'].argmax(-1) for k,x in dialogs.items()}
    counts={k:s.bincount(minlength=2).tolist() for k,s in speakers.items()}
    items=[]
    fallback=0
    for key,x in dialogs.items():
        pool=[j for j in dialogs if j[:5]==key[:5] and j[6:]!=key[6:]]
        sp=speakers[key]
        for t in range(len(sp)):
            a={k:x[k][:t+1].clone() for k in fields}
            need=sp[:t].bincount(minlength=2).tolist()
            eligible=[j for j in pool if all(c>=n for c,n in zip(counts[j],need))]
            if not eligible:fallback+=1
            donor=rng.choice(eligible or pool)
            for u,n in enumerate(need):
                dst=torch.where(sp[:t]==u)[0]
                left=n
                j=donor
                while left:
                    src=torch.where(speakers[j]==u)[0]
                    size=min(left,len(src))
                    assert size>0
                    start=rng.randrange(len(src)-size+1)
                    loc=dst[n-left:n-left+size]
                    src=src[start:start+size]
                    assert torch.equal(a['qmask'][loc],dialogs[j]['qmask'][src])
                    for k in fields[:3]:a[k][loc]=dialogs[j][k][src]
                    left-=size
                    if left:j=rng.choice([v for v in pool if v!=donor and counts[v][u]>=left] or pool)
            assert all(torch.equal(a[k][-1],x[k][t]) for k in fields)
            items.append(a)
    chunks=[]
    for i in range(0,len(items),64):
        batch={k:torch.nn.utils.rnn.pad_sequence([x[k] for x in items[i:i+64]],batch_first=True) for k in fields}
        chunks.append(predict({k:v.cuda() for k,v in batch.items()}).cpu()[:,batch['umask'].sum(1).cumsum(0)-1])
    cross=torch.cat(chunks,1)
    torch.testing.assert_close(full[:,first],cross[:,first],atol=2e-6,rtol=1e-5)
    p=full.mean(0)
    q=cross.mean(0)
    a=p.gather(1,y[:,None])
    if split=='train':
        assert list(dialogs)==list(bank)
        p=torch.cat([v[0] for v in bank.values()])
        torch.testing.assert_close(p,full.mean(0),atol=2e-6,rtol=1e-5)
        a=p.gather(1,y[:,None])
    tgt=((1-a)*rivals(q,y)).float().scatter(1,y[:,None],a)
    torch.testing.assert_close(tgt.sum(1),torch.ones(len(y)))
    assert tgt.min()>=0 and torch.equal(tgt.gather(1,y[:,None]),a)
    np.savez(root/(split+'.npz'),full=p.numpy(),single=single.mean(0).numpy(),cross=q.numpy(),seed42=full[2].numpy(),first=first.numpy(),y=y.numpy(),controlled=tgt.numpy())
    res=score(p,q,y,~first)
    res.update(multiple_donors=fallback,target_tv=(tgt-p).abs().sum(1)[~first].mean().item()/2)
    for name,v in [('full',p),('cross',q)]:
        cm=(y*6+v.argmax(1)).bincount(minlength=36).reshape(6,6).double()
        res[name]=100*(2*cm.diag()*cm.sum(1)/(cm.sum(0)+cm.sum(1))).sum().item()/len(y)
    report[split]=res
    print(split,res)
    if split=='train':
        labels=[v[1] for v in bank.values()]
        assert torch.equal(torch.cat(labels),y)
        torch.save(dict(zip(bank,zip(tgt.split(list(map(len,labels))),labels))),root/'iemocap.pt')
        meta=kd.read(prev/'iemocap.json')
        meta.update(control='cross',cache=kd.digest(root/'iemocap.pt'))
        (root/'iemocap.json').write_text(json.dumps(meta))
(root/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
print('verified')
