"""Generate full training targets for preselected methods using the archived ensembles."""
from pathlib import Path
import sys
import torch
from conditional import prepare
from decompose import decompose
from reciprocal import MODES, recipe
from panel import MODES as PANEL_MODES, recipe as panel_recipe
from budget import MODES as BUDGET, recipe as mix
from joint import MODES as JOINT, recipe as joint_recipe
from clear import MODES as CLEAR, recipe as clear_recipe


def targets(p, y, ds):
    path = Path('../O2_Support_20261215')/(ds+'.bundle')
    b = torch.load(path, weights_only=False)
    assert torch.equal(p, b['p']) and torch.equal(y, b['y'])
    for mode in sys.argv[1:]:
        assert mode.isalnum() and mode != 'mean'
        if mode in PANEL_MODES:
            t, info = panel_recipe(b, mode, root=path.parent)
        elif mode in BUDGET:
            t, info = mix(b, mode, root=path.parent)
        elif mode in CLEAR:
            t, info = clear_recipe(b, mode)
        elif mode in JOINT:
            t, info = joint_recipe(b, mode, root=path.parent)
        else:
            build = recipe if mode in MODES else decompose
            t, info = build(b, mode)
        print(ds, mode, info, flush=True)
        yield mode, t, info


if __name__ == '__main__':
    torch.set_num_threads(1)
    assert sys.argv[1:]
    if sys.argv[1:] == ['direct']:
        prepare(targets, datasets=['iemocap'])
    else:
        prepare(targets)
