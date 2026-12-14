"""Collect fixed-stage predictions for a grouped, post-hoc error audit."""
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
                path = BASE / f'teacher_{seed}' / ('final.pt' if epoch == 100 else f'epoch{epoch}.pt')
            else:
                net = model(DS)
                path = BASE / f'{DS}_0_{seed}/{epoch}.pt'
            old = reference[str(pct)]['teacher'][i]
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
        np.savez(f'{DS}_{pct}.npz', p=np.stack(probs), y=y.numpy(), group=groups)
        print(DS, pct, flush=True)


if __name__ == '__main__':
    collect()
