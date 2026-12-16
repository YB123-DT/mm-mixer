"""Keep the predeclared seed 42 in each of the four full-training teacher pools."""
from pathlib import Path
import json
import sys
import torch

root=Path.cwd()
base=root.parent
old=base/'O2_LOMOStudents_20261216'
views=base/'O2_ThreeViews_20261215'
sys.path.insert(0,str(views))
from three import mask_net,digest,RAW

torch.set_num_threads(1)
ds=sys.argv[1]
m3=ds in ('f1','f4')
names=['meldA','meldB'] if ds=='meld' else [ds]
read=lambda p:json.loads(p.read_text())
ref=read(old/f'{names[0]}_full.json')
weights=read(old/'weights.json')
assert digest(old/f'{names[0]}_full.pt')==ref['cache']
bank=torch.load(old/f'{names[0]}_full.pt',map_location='cpu',weights_only=False)
keys=list(bank)
labels=[b[1] for b in bank.values()]
if m3:
    from experiments.o2_m3ed import run
    archive=base/'O2_M3ED_20261213'/ds
    cfg=read(archive/'config.json')
    rows=run.load(RAW,RAW/cfg['pickle'])['train']
    assert list(rows)==keys and all(torch.equal(rows[k][-1],y) for k,y in zip(keys,labels))
else:
    archive=base/'O2_KDHigh_20261213'/ds
    sys.path[:0]=[str(archive/'code'),str(archive)]
    import kd
    cfg=read(archive/f'base/{ds}_O2_seed42/config.json')
    assert keys==cfg['train_dialogue_ids'] and digest(cfg['training']['pickle'])==cfg['pickle_sha256']

hashes={}
pred=[]
with torch.no_grad():
    for view in ('tav','tv','ta','av'):
        d=views/f'{ds}_{view}_teacher'
        if view=='tav':
            d=archive/('ce_42' if m3 else f'base/{ds}_O2_seed42')
        elif view=='tv':
            d=base/'O2_M3ED_Audio_20261214'/f'TV{ds[-1]}_42' if m3 else base/'O2_CSSViews_20261215'/f'{ds}_tv_42'
        path=d/'best.pt' if m3 else (d if view=='tav' else d/'fit')/'best_test.pt'
        hashes[view]=digest(path)
        assert hashes[view]==ref['teachers'][view][2]
        if m3:
            net=run.O2('m3ed_is10' if ds=='f1' else 'm3ed')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        else:
            net=kd.reload_model(cfg,path)
        if view!='tav':
            mask_net(net,view)
        net.eval()
        if m3:
            out=run.cache([net],rows,'cpu')
            assert list(out)==keys
            q=torch.cat(list(out.values()),1)[0]
        else:
            parts=[]
            seen=[]
            for batch in kd.loader(cfg,'train'):
                seen.extend(batch['dialogue_ids'])
                mask=batch['umask']
                assert torch.equal(batch['labels'][mask],torch.cat([bank[k][1] for k in batch['dialogue_ids']]))
                parts.append(net(batch)['logits'][mask].softmax(-1))
            assert seen==keys
            q=torch.cat(parts)
        pred.append(q)
        print(ds,view,len(q),flush=True)
x=torch.stack(pred).double()
assert x.min()>=0 and len(set(hashes.values()))==4
torch.testing.assert_close(x.sum(-1),torch.ones_like(x[:,:,0]),atol=1e-6,rtol=0)
for name in names:
    prior=read(old/f'{name}_full.json')
    assert prior['weights']==weights[name] and prior['teachers']==ref['teachers']
    for mode,w in [('brier',weights[name]),('equal',[.25]*4)]:
        if name=='meldB' and mode=='equal':
            continue
        assert min(w)>=0 and abs(sum(w)-1)<1e-8
        probs=(torch.tensor(w,dtype=torch.double)[:,None,None]*x).sum(0).float()
        torch.testing.assert_close(probs.sum(-1),torch.ones(len(probs)))
        if mode=='equal':
            torch.testing.assert_close(probs,x.mean(0).float())
        save=dict(zip(keys,zip(probs.split(list(map(len,labels))),labels)))
        dest=Path(f'{name}_{mode}.pt')
        torch.save(save,dest)
        meta=dict(teachers=hashes,teacher_seed=42,weights=w,method=mode,cache=digest(dest),alpha=1.,temperature=1.,n=len(probs))
        dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
        print(name,mode,w,flush=True)
