"""Keep each target's sorted probabilities fixed while varying its rival."""
import hashlib
import json
from pathlib import Path

import torch
from agreement import inputs, read


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(ds, p, y):
    src = Path('../O2_KDHigh_20261213/iemocap/T1_A1').resolve()
    path = src/'iemocap.pt' if ds == 'iemocap' else Path('f4.pt')
    data = torch.load(path, weights_only=False)
    lengths = [len(v[1]) if ds == 'iemocap' else v.shape[1] for v in data.values()]
    q = torch.cat([v[0] for v in data.values()]) if ds == 'iemocap' else p.mean(1)
    n,c = q.shape
    idx = torch.arange(n)
    other = q.clone()
    other[idx,y] = -1
    assert (other.topk(2).values.diff(dim=1)<0).all()
    best = other.argmax(1)
    for s in (0,1,42):
        for mode in ('K4','K5','K6'):
            gen = torch.Generator().manual_seed(20261214+s)
            j = best.clone()
            if mode == 'K5':
                draw = torch.randint(c-1,(n,),generator=gen)
                j = draw + (draw>=y).long()
            if mode == 'K6':
                for label in y.unique():
                    rows = idx[y==label]
                    j[rows] = best[rows[torch.randperm(len(rows),generator=gen)]]
                assert torch.equal((y*c+j).sort().values,(y*c+best).sort().values)
            t = torch.zeros_like(q)
            t[idx,y] = q[idx,y]
            t[idx,j] = 1-q[idx,y]
            assert (j!=y).all() and t.min()>=0 and torch.equal(t[idx,y],q[idx,y])
            torch.testing.assert_close(t.sum(1),torch.ones(n))
            if mode == 'K4':
                ref = t.sort(1).values
            assert torch.equal(t.sort(1).values,ref)
            name = f'{ds}_{mode}_{s}'
            if ds == 'iemocap' and mode != 'K6':
                old = torch.load(Path('../O2_Candidate_20261214')/name/'iemocap.pt',weights_only=False)
                assert list(old)==list(data) and torch.equal(torch.cat([v[0] for v in old.values()]),t)
                continue
            d = Path(name)
            d.mkdir()
            info = read(src/'iemocap.json') if ds == 'iemocap' else {}
            target = d/f'{ds}.pt'
            if ds == 'iemocap':
                for key in ('base','code','source_commit.txt'):
                    (d/key).symlink_to(src/key)
                (d/'runs').mkdir()
                torch.save(dict(zip(data,zip(t.split(lengths),y.split(lengths)))),target)
            else:
                torch.save(dict(zip(data,t.unsqueeze(0).split(lengths,1))),target)
            info.update(method=mode,n=n,match_top_other=int((j==best).sum()),
                        draw_seed=None if mode=='K4' else 20261214+s,
                        source_cache=digest(path),cache=digest(target))
            target.with_suffix('.json').write_text(json.dumps(info,indent=2))
            (d/'ready').touch()


if __name__ == '__main__':
    for ds,p,y,_ in inputs():
        prepare(ds,p,y)
    Path('prep_done').touch()
