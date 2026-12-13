"""Read-only CPU replay in the original history experiment directory."""
from pathlib import Path
import sys

import numpy as np
import torch
from history_run import (CSSDialogueDataset, DataLoader, MixerConfig, build_model,
                         collate_dialogues, mask_history, read, verify_source)


@torch.no_grad()
def replay(ds):
    for seed in (0, 1, 42):
        key = f'{ds}_O2_seed{seed}'
        base = Path('base') / key
        cfg = read(base / 'config.json')
        verify_source(cfg)
        data = CSSDialogueDataset(cfg['training']['pickle'], ds, 'test')
        loader = DataLoader(data, batch_size=cfg['training']['batch_size'],
                            shuffle=False, collate_fn=collate_dialogues)
        saved = torch.load(base / 'best_test.pt', map_location='cpu', weights_only=False)
        model = build_model(MixerConfig(**cfg['model']))
        model.load_state_dict(saved['model'], strict=True)
        model.eval()
        values = {}
        for mode, path in [('full', base / 'best_test_predictions.json'),
                           ('self', Path('masked') / (key + '.json'))]:
            if mode == 'self':
                for block in model.blocks:
                    block.temporal.register_forward_hook(mask_history)
            z = torch.cat([model(b)['logits'][b['umask'].bool()] for b in loader])
            assert z.argmax(-1).tolist() == read(path)['predictions']
            values[mode] = z.softmax(-1).numpy()
        np.savez_compressed(Path('confidence') / key, **values)
        print(key, 'verified', flush=True)


if __name__ == '__main__':
    replay(sys.argv[1])
