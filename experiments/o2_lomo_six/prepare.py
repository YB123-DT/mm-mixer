"""Average three TAV teachers and retain seed 42 for each two-modality view."""
from pathlib import Path
import hashlib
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
            hashes[view]=ref['teachers']['tav']
            if m3:
                source=base/'O2_ViewTransfer_20261215'
                info=read(source/f'{ds}.json')['tav']
                orig=torch.load(source/f'{ds}.pt',map_location='cpu',weights_only=True)
                raw=torch.cat(list(orig.values()),1)
                assert info['weights']==hashes[view] and raw.shape[0]==3
                assert hashlib.sha256(raw.numpy().tobytes()).hexdigest()==info['probs']
                tav=raw.mean(0)
            else:
                source=archive/'T1_A1'
                info=read(source/f'{ds}.json')
                assert list(info['teachers'].values())==hashes[view] and digest(source/f'{ds}.pt')==info['cache']
                orig=torch.load(source/f'{ds}.pt',map_location='cpu',weights_only=False)
                assert all(torch.equal(orig[k][1],y) for k,y in zip(keys,labels))
                tav=torch.cat([p for p,y in orig.values()])
            assert list(orig)==keys
            pred.append(tav)
            continue
        elif view=='tv':
            d=base/'O2_M3ED_Audio_20261214'/f'TV{ds[-1]}_42' if m3 else base/'O2_CSSViews_20261215'/f'{ds}_tv_42'
        path=d/'best.pt' if m3 else d/'fit'/'best_test.pt'
        hashes[view]=digest(path)
        assert hashes[view]==ref['teachers'][view][2]
        if m3:
            net=run.O2('m3ed_is10' if ds=='f1' else 'm3ed')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        else:
            net=kd.reload_model(cfg,path)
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
assert x.min()>=0 and len(set(hashes['tav']+[hashes[v] for v in ('tv','ta','av')]))==6
torch.testing.assert_close(x.sum(-1),torch.ones_like(x[:,:,0]),atol=1e-6,rtol=0)
for name in names:
    prior=read(old/f'{name}_full.json')
    assert prior['weights']==weights[name] and prior['teachers']==ref['teachers']
    mode,w='brier',weights[name]
    assert min(w)>=0 and abs(sum(w)-1)<1e-8
    probs=(torch.tensor(w,dtype=torch.double)[:,None,None]*x).sum(0).float()
    torch.testing.assert_close(probs.sum(-1),torch.ones(len(probs)))
    save=dict(zip(keys,zip(probs.split(list(map(len,labels))),labels)))
    dest=Path(f'{name}_{mode}.pt')
    torch.save(save,dest)
    meta=dict(teachers=hashes,teacher_seeds=dict(tav=[0,1,42],tv=[42],ta=[42],av=[42]),weights=w,method=mode,cache=digest(dest),alpha=1.,temperature=1.,n=len(probs))
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print(name,mode,w,flush=True)
