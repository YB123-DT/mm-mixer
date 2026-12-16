"""Prefix invariance and padded-versus-single inference on the official validation split."""
import json
import sys
from pathlib import Path

import torch

from extra import PICKLE, ROOT, batches, build, forward, load

name = sys.argv[1]
net, args = build(name, 0)
net.load_state_dict(torch.load(Path('runs', name+'_0', 'best.pt'), weights_only=True))
net.eval()
rows = load(ROOT, PICKLE)['val']
keys = sorted(rows, key=lambda k: len(rows[k][-1]))
key = keys[len(keys)//2]
length = len(rows[key][-1])
cut = length//2
longer = keys[-1]
assert cut > 0 and key != longer
with torch.no_grad():
    def evaluate(subset):
        _, b = next(batches(subset, 'cuda'))
        return forward(net, name, b)[0]
    ref = evaluate({key:rows[key]})
    pad = evaluate({key:rows[key], longer:rows[longer]})[:length]
    pre = evaluate({key:tuple(x[:cut] for x in rows[key])})
    adversarial = [x.clone() for x in rows[key]]
    for x in adversarial[:3]:
        x[cut:] = 5*torch.randn_like(x[cut:])
    adversarial[3][cut:] = adversarial[3][cut:].flip(-1)
    alt = evaluate({key:tuple(adversarial)})
    errors = dict(padding=(ref-pad).abs().max().item(),
                  prefix=(ref[:cut]-pre).abs().max().item(),
                  future=(ref[:cut]-alt[:cut]).abs().max().item())
    assert max(errors.values()) < 1e-4, errors
    print(errors)
    Path(name+'_prefix.json').write_text(json.dumps(errors,indent=2)+'\n')
