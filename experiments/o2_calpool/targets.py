import sys
from pathlib import Path
src=Path('../O2_LOMOSix_20261216/prepare.py').read_text()
exec(src.split('for name in names:')[0])
name='meldB' if ds=='meld' else ds
spec=read(Path(name+'_reg.json'))
assert spec['views']==['tav','tv','ta','av']
saved=torch.load(base/f'O2_Table5_20261216/{name}_teacher.pt',map_location='cpu',weights_only=False)
assert hashes==read(base/f'O2_Table5_20261216/{name}_teacher.json')['teachers']
prior=x.new_tensor(spec['prior'])[:,None,None]
reg=x.new_tensor(spec['reg'])[:,None,None]
temp=x.new_tensor(spec['temperature'])[:,None,None]
assert list(saved)==keys and torch.equal((x*prior).sum(0).float(),torch.cat([saved[k][0] for k in keys]))
for mode,w in [('linear',reg),('prior',prior),('poe',reg)]:
    probs=((x*w).sum(0) if mode=='linear' else ((x.clamp_min(1e-12).log()/temp)*w).sum(0).softmax(-1)).float()
    torch.testing.assert_close(probs.sum(1),torch.ones(len(probs)))
    dest=Path(f'{name}_{mode}.pt')
    torch.save(dict(zip(keys,zip(probs.split(list(map(len,labels))),labels))),dest)
    meta=dict(method=mode,teachers=hashes,calibration=spec,cache=digest(dest),alpha=1.,temperature=1.,n=len(probs))
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
