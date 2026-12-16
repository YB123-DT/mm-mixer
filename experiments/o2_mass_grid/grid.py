"""Only change the TV weight on the annotated class. Use the archived Mass runner."""
import json
from pathlib import Path
import torch
import factor

MODES = {f'mass{i}': i/10 for i in range(1,5)}


def prepare(ds):
    q, half, y, keys, lengths, spec = factor.inputs(ds)
    m3 = ds == 'f4'
    source = Path('../O2_ViewCount_20261215/tvonly.pt') if m3 else factor.CSS/f'{ds}_tv.pt'
    bank = torch.load(source, map_location='cpu', weights_only=False)
    assert list(bank)==keys
    if m3:
        tv = torch.cat(list(bank.values()),1)[0]
    else:
        tv, labels = map(torch.cat,zip(*bank.values()))
        assert torch.equal(labels,y)
    assert torch.equal((q+tv)/2,half)
    idx = torch.arange(len(y)), y
    old = torch.load(Path('../O2_ViewFactor_20261215')/f'{ds}_mass'/f'{ds}.pt',weights_only=False)
    assert list(old)==keys
    target = torch.cat(list(old.values()),1)[0] if m3 else torch.cat([v[0] for v in old.values()])
    assert torch.equal(factor.combine(half,q,y),target)
    for mode, alpha in MODES.items():
        target = factor.combine((1-alpha)*q+alpha*tv,q,y)
        torch.testing.assert_close(target[idx],torch.lerp(q[idx],tv[idx],alpha))
        path = Path(f'{ds}_{mode}')
        path.mkdir()
        file = path/f'{ds}.pt'
        bank = dict(zip(keys,target[None].split(lengths,1) if m3 else zip(target.split(lengths),y.split(lengths))))
        torch.save(bank,file)
        info = dict(spec)
        info.update(method=mode,tv_alpha=alpha,tv_sha256=factor.views.digest(source),
                    target=factor.sha(target),true_mass=target[idx].mean().item(),
                    cache=factor.views.digest(file),rival_source='TAV',n=len(y))
        (path/f'{ds}.json').write_text(json.dumps(info,indent=2))
        print(ds,mode,len(y),info['true_mass'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for ds in ('iemocap','meld','f4'):
        prepare(ds)
