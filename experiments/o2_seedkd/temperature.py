"""Soften the teachers only; preserve the archived student loss and optimizer."""
from pathlib import Path
import json
import torch
import kd


def entropy(q):
    return -(q * q.clamp_min(1e-30).log()).sum(-1).mean().item()


def prepare():
    cfg = kd.setup('iemocap',0)
    ids = cfg['train_dialogue_ids']
    assert not set(ids).intersection(cfg['test_dialogue_ids'])
    replay = Path('prior/diversity/train_T3.pt')
    old, new, y = torch.load(replay,map_location='cpu',weights_only=True)
    assert old.shape == new.shape == (5810,3,6)
    sources = {}
    for name, x, folder in [('D0',old,Path('prior/source/multi')),
                             ('D1',new,Path('prior/multi_retry/T3'))]:
        meta = kd.read(folder/'iemocap.json')
        assert meta['cache']==kd.digest(folder/'iemocap.pt')
        assert meta['teachers']=={str(s):kd.digest(folder/'base'/f'iemocap_O2_seed{s}'/'best_test.pt')
                                   for s in kd.SEEDS}
        cache = torch.load(folder/'iemocap.pt',map_location='cpu',weights_only=False)
        assert list(cache)==ids
        q, labels = zip(*(cache[k] for k in ids))
        assert torch.equal(torch.cat(labels), y)
        torch.testing.assert_close(x.mean(1),torch.cat(q))
        sources[name]=meta
    ref, baseline = old.double().mean(1),new.double().mean(1)
    logp = new.double().clamp_min(1e-30).log()

    def target(t):
        return (logp/t).softmax(-1).mean(1)

    torch.testing.assert_close(target(1),baseline,atol=2e-7,rtol=1e-6)
    goal = entropy(ref)
    lo, hi = 1., 10.
    assert entropy(target(lo)) < goal < entropy(target(hi))
    for _ in range(48):
        mid = (lo+hi)/2
        if entropy(target(mid))<goal:
            lo=mid
        else:
            hi=mid
    targets = dict(D0=(1,ref), D1=(1,baseline), D2=(1.5,target(1.5)),
                   D3=(2.,target(2.)), D4=(mid,target(mid)), D5=(1,(ref+baseline)/2))
    stats={}
    for name,(t,q) in targets.items():
        q=q.float()
        assert q.isfinite().all() and q.min()>=0
        torch.testing.assert_close(q.sum(1),torch.ones(len(y)))
        stats[name]=dict(temperature=t,entropy=entropy(q.double()),
                         true_mass=q.gather(1,y[:,None]).double().mean().item(),
                         accuracy=(q.argmax(1)==y).double().mean().item())
        print(name,stats[name],flush=True)
        if name=='D4':
            assert abs(stats[name]['entropy']-goal)<1e-7
        if name in ('D0','D1'):
            continue
        d=Path(name)
        (d/'runs').mkdir(parents=True)
        for key in ('base','code','source_commit.txt'):
            (d/key).symlink_to('../'+key)
        bank={k:(p.clone(),v.clone()) for k,p,v in zip(ids,q.split([len(a) for a in labels]),labels)}
        torch.save(bank,d/'iemocap.pt')
        meta=dict(mode=name,cache=kd.digest(d/'iemocap.pt'),sources=sources,
                  replay=kd.digest(replay),stats=stats[name])
        (d/'iemocap.json').write_text(json.dumps(meta))
    Path('targets.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(1)
    prepare()
