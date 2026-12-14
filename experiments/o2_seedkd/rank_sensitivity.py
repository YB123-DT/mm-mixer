"""Frozen final teachers, rank x modality sensitivity factorial. Train data only."""
from pathlib import Path
import json
import torch
from .axis_time import DS, BASE, IEM, SEEDS, inputs, batches, model, forward, kd
from .attenuate import control


def rank_mass(z,y):
    errors = z.log_softmax(-1).masked_fill(torch.nn.functional.one_hot(y,z.shape[-1]).bool(),-torch.inf)
    difficulty = errors.logsumexp(-1).logsumexp(0)
    rank = torch.empty_like(difficulty)
    for c in y.unique():
        ix = torch.where(y==c)[0]
        order = ix[difficulty[ix].argsort(descending=True,stable=True)]
        rank[order] = (torch.arange(len(ix),dtype=torch.double)+.5)/len(ix)
    return (1-.5*(1-rank)**4).float()


@torch.inference_mode()
def prepare():
    rows = inputs('train')
    lengths = [len(r[-1]) for r in rows.values()]
    y = torch.cat([r[-1] for r in rows.values()])
    logpath = BASE/('logits100.pt' if IEM else f'{DS}_logits50.pt')
    stored = torch.load(logpath,map_location='cpu',weights_only=True)
    assert list(stored)==list(rows)
    z = torch.cat([stored[k][0] if IEM else stored[k] for k in rows],1).double()
    p = z.softmax(-1).mean(0).float()
    epoch = 'kd100' if IEM else f'{DS}_50'
    old = torch.load(BASE/f'{epoch}.pt',weights_only=True,map_location='cpu')
    assert list(old)==list(rows)
    assert torch.equal(y,torch.cat([old[k][1] for k in rows]))
    torch.testing.assert_close(p,torch.cat([old[k][0] for k in rows]),atol=2e-6,rtol=1e-5)
    nets, hashes = [], []
    for seed in SEEDS:
        net = kd.train.build_model(kd.train.MixerConfig(**kd.setup(DS,seed)['model'])) if IEM else model(DS)
        path = BASE/(f'teacher_{seed}/final.pt' if IEM else f'{DS}_0_{seed}/50.pt')
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        nets.append(net.cuda().eval())
        hashes.append(kd.digest(path))
    parts = []
    for _,b in batches(rows,'cuda'):
        views = []
        for m in ('','t','a','v'):
            x = dict(b,**{m:torch.zeros_like(b[m])}) if m else b
            views.append(torch.stack([forward(net,x)[b['umask']].softmax(-1) for net in nets]).mean(0).cpu())
        parts.append(torch.stack(views))
    probs = torch.cat(parts,1)
    torch.testing.assert_close(p,probs[0],rtol=2e-4,atol=3e-5)
    ix = torch.arange(len(y))
    sensitivity = (probs[0,ix,y]-probs[1:,ix,y]).clamp_min(0).mean(0)
    rank = rank_mass(z,y)
    audit = dict(dataset=DS,n=len(y),teachers=hashes,logits=kd.digest(logpath),
                 mean_sensitivity=sensitivity.mean().item())
    for mode,mass in [('R1',rank),('R2',p[ix,y]-.5*sensitivity),('R3',rank-.5*sensitivity)]:
        assert mass.min()>=-1e-6
        q = control(p,torch.nn.functional.one_hot(y,p.shape[1]).float()*mass.clamp_min(0)[:,None]
                    +(1-torch.nn.functional.one_hot(y,p.shape[1]).float())*((1-mass.clamp_min(0))/(p.shape[1]-1))[:,None],y)
        target = dict(zip(rows,zip(q.split(lengths),y.split(lengths))))
        if mode=='R1' and IEM:
            ref = torch.load('../O2_KDFinalRank_20261214/finalRank.pt',weights_only=True,map_location='cpu')
            assert all(torch.equal(target[k][0],ref[k][0]) for k in rows)
        else:
            torch.save(target,('' if IEM else DS+'_')+mode+'.pt')
        audit[mode]=dict(mean=mass.mean().item(),accuracy=(q.argmax(1)==y).float().mean().item())
    Path(f'{DS}_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)


if __name__=='__main__':
    prepare()
