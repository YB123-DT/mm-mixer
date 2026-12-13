"""Replay W2, W3 posteriors and disable W2 intra updates for a paired comparison."""
import sys
from pathlib import Path

import numpy as np
import torch

from axis_run import AxisModel, read, train


@torch.no_grad()
def replay(ds):
    for seed in (0,1,42):
        key = f'{ds}_O2_seed{seed}'
        cfg = read(Path('base')/key/'config.json')
        data = train.CSSDialogueDataset(cfg['training']['pickle'], ds, 'test')
        assert data.dialogue_ids == cfg['test_dialogue_ids']
        loader = train.DataLoader(data, batch_size=32, collate_fn=train.collate_dialogues)
        values = {}
        for variant in ('W2','W3'):
            run = Path('runs')/variant/key
            model = AxisModel(train.MixerConfig(**cfg['model']),variant).eval()
            saved = torch.load(run/'best_test.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model'],strict=True)
            def probabilities():
                return torch.cat([model(b)['logits'][b['umask']] for b in loader]).softmax(-1).numpy()
            values[variant] = probabilities()
            assert values[variant].argmax(1).tolist() == read(run/'audit.json')['full']
            if variant=='W2':
                for block in model.blocks:
                    block.temporal.keep_intra = False
                values['no_intra'] = probabilities()
        np.savez_compressed(Path('paired_replay')/key,**values)
        print(key,'verified',flush=True)


if __name__=='__main__':
    replay(sys.argv[1])
