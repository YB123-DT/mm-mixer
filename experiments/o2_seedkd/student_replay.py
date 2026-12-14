"""Collect student predictions aligned with the cached teacher interventions."""
from pathlib import Path
import numpy as np
import torch
from .axis_transfer import DS, IEM, BASE, SEEDS, PCT, inputs, kd, model, batches, forward, score


@torch.inference_mode()
def collect():
    rows = inputs('test')
    y = torch.cat([r[-1] for r in rows.values()])
    groups = np.repeat(np.arange(len(rows)), [len(r[-1]) for r in rows.values()])
    data = list(batches(rows, 'cuda'))
    reference = kd.read(Path('../O2_KDTransfer_20261214') / f'{DS}.json')['test']
    for pct in PCT:
        epoch = pct if IEM else pct // 2
        probs = []
        for i, seed in enumerate(SEEDS):
            if IEM:
                net = kd.train.build_model(kd.train.MixerConfig(**kd.setup(DS, seed)['model']))
                path = BASE / f'kd{epoch}_{seed}/final.pt'
            else:
                net = model(DS)
                path = BASE / f'{DS}_{epoch}_{seed}/50.pt'
            old = reference[str(pct)]['student'][i]
            assert kd.digest(path) == old['sha256']
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            net.cuda().eval()
            views = []
            for remove in ('', 'a', 't', 'v'):
                parts = []
                for _, b in data:
                    x = dict(b, **{remove: torch.zeros_like(b[remove])}) if remove else b
                    parts.append(forward(net, x)[b['umask']])
                views.append(torch.cat(parts).cpu())
            p = torch.stack(views).double().softmax(-1)
            for key, value in score(y, p).items():
                assert abs(value - old[key]) < 1e-6
            probs.append(p.numpy())
        cache = Path('../O2_KDMean_20261214') / f'{DS}_{pct}.npz'
        with np.load(cache) as ref:
            np.testing.assert_array_equal(y.numpy(), ref['y'])
            np.testing.assert_array_equal(groups, ref['group'])
        np.savez(f'{DS}_{pct}.npz', p=np.stack(probs), y=y.numpy(), group=groups)
        print(DS, pct, flush=True)


if __name__ == '__main__':
    collect()
