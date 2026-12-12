"""Check that joint matrices and shared parameters really changed as intended."""
from pathlib import Path
import torch
import json

out={}
for p in sorted(Path('runs').glob('*/verify.json')):
    info=json.loads(p.read_text())
    mode=info['mode']
    ck=torch.load(p.parent/'best_test.pt',map_location='cpu')['model']
    if mode=='joint':
        records=[]
        for layer in (0,1):
            v=ck[f'blocks.{layer}.temporal.joint']
            assert v.shape==(2,8,3,3)
            assert v.isfinite().all()
            off=v[:,:][...,~torch.eye(3,dtype=torch.bool)]
            assert (off.norm(dim=-1)>0).all()
            records.append(dict(weights=v.tolist(),off_abs_mean=off.abs().mean((1,2)).tolist(),
                                head_sd=off.std(1).mean(1).tolist()))
        out[p.parent.name]=records
    if mode=='share':
        assert all(torch.equal(x,ck[k.replace('blocks.0.','blocks.1.')]) for k,x in ck.items() if k.startswith('blocks.0.'))
        out[p.parent.name]='tied weights identical'
    if mode=='rank':
        assert all(ck[f'blocks.{i}.ffn.{j}.0.weight'].shape[0]==128 for i in range(2) for j in (0,3))
        out[p.parent.name]='both layers factorized'
assert len(out)==18
Path('weights_audit.json').write_text(json.dumps(out,indent=1)+'\n')
