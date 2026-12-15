"""Generate full training targets for preselected methods using the archived ensembles."""
from pathlib import Path
import sys
import torch
from conditional import prepare
from decompose import decompose
from reciprocal import MODES, recipe


def targets(p, y, ds):
    path = Path('../O2_Support_20261215')/(ds+'.bundle')
    b = torch.load(path, weights_only=False)
    assert torch.equal(p, b['p']) and torch.equal(y, b['y'])
    for mode in sys.argv[1:]:
        assert mode.isalnum() and mode != 'mean'
        build = recipe if mode in MODES else decompose
        t, info = build(b, mode)
        print(ds, mode, info, flush=True)
        yield mode, t, info


if __name__ == '__main__':
    torch.set_num_threads(1)
    assert sys.argv[1:]
    prepare(targets)
