"""Run on CPU in tsne_baselines_20260728. Write private replay data to stdout."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


runs = []
for model in ('css', 'sdt'):
    for ds in ('iemocap', 'meld'):
        base = Path('results') / model / ds
        meta = json.loads((base / 'metrics.json').read_text())
        assert meta['causal_context'] is True and meta['dataset'].lower() == ds
        file = base / 'features.npz'
        with np.load(file) as data:
            labels = data['labels'].tolist()
            if model == 'css':
                predictions = data['predictions'].tolist()
                seed = int(Path(meta['checkpoint']).parts[-3].removeprefix('seed'))
                epoch = meta['checkpoint_epoch']
                acc, wf1 = meta['accuracy'], meta['weighted_f1']
                repo = (Path('/data2/yb/reproduction_workspace/runs/CSS/causal_iemocap_10seeds') /
                        f'seed{seed}/code' if ds == 'iemocap' else Path('../CSS_causal_meld'))
                checkpoint_sha = 'archived_predictions'
            else:
                repo = Path('SDT')
                checkpoint = base / 'model.pt'
                checkpoint_sha = digest(checkpoint)
                state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                assert str(data['representation']) == 'all_transformer_out'
                x = torch.from_numpy(data['features'])
                logits = torch.nn.functional.linear(x, state['all_output_layer.weight'],
                                                     state['all_output_layer.bias'])
                predictions = logits.argmax(-1).tolist()
                seed = meta['seed']
                epoch, acc, wf1 = (meta['best'][k] for k in ('epoch', 'acc', 'wf1'))
        runs.append(dict(model=model, dataset=ds, seed=seed, epoch=epoch, acc=acc, wf1=wf1,
                         labels=labels, predictions=predictions, checkpoint_sha=checkpoint_sha,
                         source_sha=digest(file), pickle_sha=digest(repo/'data'/f'{ds}_multimodal_features.pkl'),
                         torch_version=torch.__version__))
json.dump(runs, sys.stdout)
