"""Verify matched student targets against the archived TAV conditionals."""
from pathlib import Path
import torch
import json
torch.set_num_threads(1)
load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
result={}
for name in ('iemocap','f1','f4','meldA','meldB'):
    ds='meld' if name.startswith('meld') else name
    banks=[load(f'{name}_{mode}.pt') for mode in ('full','mass')]
    assert list(banks[0])==list(banks[1])
    (a,y),(b,z)=[tuple(map(torch.cat,zip(*bank.values()))) for bank in banks]
    if ds.startswith('f'):
        original=load(f'../O2_ViewTransfer_20261215/{ds}.pt')
        ref=torch.cat(list(original.values()),1).mean(0)
    else:
        original=load(f'../O2_KDHigh_20261213/{ds}/T1_A1/{ds}.pt')
        ref,truth=map(torch.cat,zip(*original.values()))
        assert torch.equal(truth,y)
    assert list(original)==list(banks[0]) and torch.equal(y,z)
    mask=torch.nn.functional.one_hot(y,a.shape[-1]).bool()
    assert torch.equal(a[mask],b[mask])
    def conditional(q):
        r=q.double().masked_fill(mask,0)
        return r/r.sum(1,keepdim=True).clamp_min(1e-30)
    active=b[mask]<1
    err=(conditional(b)-conditional(ref))[active].abs().max().item()
    assert err<1e-6
    result[name]=dict(n=len(y),max_rival_error=err,mean_tv_distance=(a-b).abs().sum(1).mean().item()/2,
                      mean_change_from_tav_y=(a[mask]-ref[mask]).abs().mean().item())
    print(name,result[name])
Path('audit.json').write_text(json.dumps(result,indent=2)+'\n')
