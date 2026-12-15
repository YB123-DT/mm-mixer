"""Verify which vote teachers can be reused, then save ordered training probabilities."""
import os
from pathlib import Path
import torch
from budget import direct, TRIOS, recipe
from panel_cache import iemocap, digest, SEEDS, FULL

NEW = Path('../O2_DirectVote_20261215')


def check_targets(ds, b):
    v = direct(b)
    assert torch.equal(v, direct({k: b[k] for k in ('y', 'h', 'valid')}))
    if ds.startswith('cv'):
        alt = torch.load(Path('directfit')/(ds+'_direct.pt'), weights_only=True)
    elif ds == 'iemocap':
        t = torch.load(NEW/'iemocap_direct/iemocap.pt', weights_only=False)
        assert list(t) == b['keys']
        alt = torch.cat([x[0] for x in t.values()])
    else:
        t = torch.load(FULL/'f4_human/f4.pt', weights_only=True)
        assert list(t) == b['keys'] and b['valid'].all()
        alt = torch.cat(list(t.values()), 1)[0]
    assert torch.equal(v, alt)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print('device', os.environ['CUDA_VISIBLE_DEVICES'], flush=True)
    for ds in ['f4', 'cv1', 'cv2', 'cv3', 'cv4', 'iemocap']:
        b = torch.load(ds+'.bundle', weights_only=False)
        check_targets(ds, b)
        if ds == 'f4':
            panel = torch.load('f4.panel', weights_only=True)
            v, hashes = panel['probs'], panel['hashes']
            assert b['keys'] == panel['keys'] and torch.equal(panel['y'], b['y'])
            for s in SEEDS:
                assert hashes[s]['checkpoint'] == digest(FULL/f'f4_human_{s}/best.pt')
        else:
            fold = int(ds[-1]) if ds.startswith('cv') else None
            v, hashes = iemocap(b, fold, direct=True)
        assert v.shape == b['p'].shape and torch.isfinite(v).all()
        torch.testing.assert_close(v.sum(-1), torch.ones_like(v[..., 0]))
        path = Path(ds+'.direct')
        torch.save(dict(hashes=hashes, probs=v, keys=b['keys'], y=b['y']), path)
        for group in (TRIOS[:3], TRIOS[3:]):
            w = torch.stack([recipe(b, mode)[0] for mode in group]).mean(0)
            torch.testing.assert_close(w, recipe(b, 'six')[0], rtol=0, atol=2e-7)
        print(ds, digest(path), tuple(v.shape), hashes, flush=True)
