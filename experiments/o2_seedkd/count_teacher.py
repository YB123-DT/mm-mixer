"""Fit two extra O2 teachers, reusing the original training protocol."""
import argparse
from pathlib import Path
import sys
import kd

seed = int(sys.argv[1])
assert seed in (43, 44)
cfg = kd.setup('meld', 0)
dest = Path('base')/f'meld_O2_seed{seed}'
if sys.argv[2] == 'fit':
    args = dict(cfg['training'], seed=seed, output=str(dest.resolve()))
    kd.train.run_training(argparse.Namespace(**args), kd.train.MixerConfig(**cfg['model']))
else:
    kd.torch.set_num_threads(1)
    model = kd.reload_model(cfg, dest/'best_test.pt')
    assert kd.train.evaluate(model,kd.loader(cfg,'test'),'cpu') == kd.read(dest/'best_test_predictions.json')
    kd.cache('meld',(seed,))
    print(seed, 'verified')
