"""CPU replay from O2_KDStage_20261214 with its original PYTHONPATH."""
from pathlib import Path
import sys
import torch
import numpy as np
from experiments.o2_seedkd.folds import build, cfg, kd, stages, seeds

root = Path('../O2_KDCountI_20261213')
batches = list(kd.loader(cfg,'test'))
out = dict(y=torch.cat([b['labels'][b['umask'].bool()] for b in batches]).numpy())
@torch.inference_mode()
def predict(state):
    model = build()
    model.load_state_dict(state, strict=True)
    model.eval()
    return torch.cat([model(b)['logits'][b['umask'].bool()].softmax(-1) for b in batches]).numpy()

for seed in (*seeds,43,44):
    path = root/f'base/iemocap_O2_seed{seed}/best_test.pt'
    assert kd.digest(path)==kd.read(root/f's{seed}/iemocap.json')['teachers'][str(seed)]
    out[f's{seed}'] = predict(torch.load(path,map_location='cpu',weights_only=False)['model'])
for e in stages:
    name = 'final.pt' if e==100 else f'epoch{e}.pt'
    out[f'e{e}'] = np.mean([predict(torch.load(Path(f'teacher_{s}')/name,map_location='cpu',weights_only=True)) for s in seeds],axis=0)
np.savez(sys.argv[1],**out)
