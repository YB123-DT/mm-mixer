"""Replay the archived CE and KD predictions, and count favorable and adverse changes."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from experiments.o2_seedkd import views

ROOT = Path.cwd()


def save(name, rows):
    with (ROOT/name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def replay(ds):
    src = ROOT.parent/'O2_KDViews_20261214'
    ref = views.read(src/f'{ds}.json')
    rows, full = [], []
    for i, (model, batches, metrics, path) in enumerate(views.inputs(ds)):
        group = 'teacher' if i < 3 else 'student'
        assert ref['checkpoints'][i] == {'sha256': views.digest(path), 'epoch': metrics['epoch']}
        labels = torch.cat([b['labels'][b['umask'].bool()] for b in batches]).numpy()
        if i == 0:
            y = labels
        np.testing.assert_array_equal(y, labels)
        baseline = None
        for index, remove in enumerate(('', 't', 'a', 'v')):
            parts = []
            for b in batches:
                bb = dict(b)
                if remove:
                    bb[remove] = torch.zeros_like(bb[remove])
                    bb.pop('physical_available', None)
                z = model(bb)
                if isinstance(z, dict):
                    z = z['logits']
                parts.append(z[b['umask'].bool()].softmax(-1))
            p = torch.cat(parts).numpy()
            pred = p.argmax(1)
            if index == 0:
                baseline = pred
                full.append(p)
                np.testing.assert_allclose(views.wf(y, pred), ref[group]['wf1'][i % 3], atol=1e-6)
                if 'predictions' in metrics:
                    np.testing.assert_array_equal(pred, metrics['predictions'])
                continue
            flip = baseline != pred
            fixed = flip & (pred == y)
            lost = flip & (baseline == y)
            other = flip & ~fixed & ~lost
            drop = views.wf(y, baseline)-views.wf(y, pred)
            for x, key in ((100*flip.mean(), 'flip_tav'), (drop, 'drop_tav')):
                np.testing.assert_allclose(x, ref[group][key][i % 3][index-1], atol=1e-6)
            rows.append(dict(dataset=ds, group=group, seed=views.SEEDS[i % 3], remove=remove,
                             n=len(y), flip=flip.sum(), fixed=fixed.sum(), lost=lost.sum(),
                             changed_wrong=other.sum(), wf1_drop=drop))
    ps = np.stack(full)
    ok = ps.argmax(-1) == y
    blind, kd_blind = ~ok[:3].any(0), ~ok[3:].any(0)
    assert (blind.sum(), kd_blind.sum()) == (ref['teacher']['all_wrong'], ref['student']['all_wrong'])
    np.testing.assert_array_equal(ok[3:, blind].sum(1), ref['by_teacher_correct_count'][0]['student_correct'])
    save(ds+'_flips.csv', rows)
    save(ds+'_blind.csv', [dict(dataset=ds, n=len(y), ce_all_wrong=blind.sum(), kd_all_wrong=kd_blind.sum(),
                                both=(blind & kd_blind).sum(), newly_shared=(~blind & kd_blind).sum(),
                                any_recovery=(blind & ~kd_blind).sum(), total_recovered=ok[3:, blind].sum(),
                                base_acc=100*ok[:3].mean(), kd_acc=100*ok[3:].mean())])
    if ds in ('f1', 'f4'):
        # Private cache for overlap checks, with dialogue order from the canonical reader.
        torch.save((torch.from_numpy(ps), torch.from_numpy(y)), ROOT/(ds+'.private'))


if __name__ == '__main__':
    torch.set_num_threads(1)
    replay(sys.argv[1])
