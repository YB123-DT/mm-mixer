"""Replay selected graph checkpoints with original, unvectorized causal operators."""
import json
import sys
from pathlib import Path

import torch

from graphs import ARCH, evaluate, setup, load

name = sys.argv[1]
sys.path.insert(0, str(Path(ARCH[name][0]).resolve()))
root = Path('/data2/yb/datasets/M3ED/official')
path, = root.glob('Asent_wav2vec_zh2chmed2e5last*Lsent_cls*.pkl')
data = load(root, path)
net, _ = setup(name)
net.cuda()
for arg in sys.argv[2:]:
    folder = Path(arg)
    metrics = json.loads((folder/'metrics.json').read_text())
    net.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True))
    report = evaluate(net, name, data['test'], ARCH[name][2])
    print(name, arg, report, flush=True)
    (folder/'replay.json').write_text(json.dumps(report, indent=2))
    assert all(metrics[k] == v for k, v in report.items())
