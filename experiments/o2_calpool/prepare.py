from pathlib import Path
import sys,torch,json
prefix=Path('../O2_LOMOSix_20261216/prepare.py').read_text().split('for name in names:')[0]
sys.argv=['prepare.py','iemocap']
exec(prefix)
spec=read(Path('calibration.json'))
baseline=base/'O2_Table5_20261216/iemocap_teacher.pt'
saved=torch.load(baseline,map_location='cpu',weights_only=False)
assert list(saved)==keys and hashes==read(baseline.with_suffix('.json'))['teachers']
calc=(x*x.new_tensor([.5,1/6,1/6,1/6])[:,None,None]).sum(0).float()
assert torch.equal(calc,torch.cat([saved[k][0] for k in keys]))
coef=x.new_tensor(spec['weights'])/x.new_tensor(spec['temps'])
p=(x.clamp_min(1e-12).log()*coef[:,None,None]).sum(0).softmax(-1).float()
torch.testing.assert_close(p.sum(1),torch.ones(len(p)))
dest=Path('iemocap.pt')
torch.save(dict(zip(keys,zip(p.split(list(map(len,labels))),labels))),dest)
meta=dict(teachers=hashes,calibration=spec,alpha=1.,temperature=1.,cache=digest(dest))
dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
