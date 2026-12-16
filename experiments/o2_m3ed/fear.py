"""CPU replay of M3ED f4 checkpoints in the original run directory."""
import json
from pathlib import Path

import torch
from experiments.o2_m3ed.run import O2, load, batches, LABELS, SEEDS, f1_score

cfg = json.loads(Path('f4/config.json').read_text())
root = Path('/data2/yb/datasets/M3ED/official')
data = load(root, root / cfg['pickle'])
fear = LABELS.index('Fear')
report = dict(labels=LABELS, feature=cfg['pickle'], sha256=cfg['sha256'])
for split, rows in data.items():
    report[split] = torch.cat([r[-1] for r in rows.values()]).bincount().tolist()
print(report, flush=True)
with torch.no_grad():
    for stage in ['ce', 'kd']:
        for seed in SEEDS:
            path = Path(f'f4/{stage}_{seed}')
            net = O2('m3ed').eval()
            net.load_state_dict(torch.load(path/'best.pt', map_location='cpu', weights_only=True))
            scores, labels = [], []
            for _, b in batches(data['test'], 'cpu'):
                scores.append(net(b)[b['umask']].softmax(-1))
                labels.append(b['y'][b['umask']])
            p, y = torch.cat(scores), torch.cat(labels)
            pred = p.argmax(-1)
            wf1 = f1_score(y, pred, average='weighted') * 100
            assert abs(wf1 - json.loads((path/'metrics.json').read_text())['test']['wf1']) < 1e-5
            subset = p[y == fear]
            row = dict(wf1=wf1, predicted_fear=int((pred==fear).sum()),
                       on_fear=pred[y==fear].bincount(minlength=7).tolist(),
                       top2=int((subset.topk(2).indices==fear).sum()),
                       mean_fear_prob=subset[:, fear].mean().item())
            report[path.name] = row
            print(path.name, row, flush=True)
Path('fear_f4.json').write_text(json.dumps(report, indent=2)+'\n')
with torch.no_grad():
    teachers = []
    for seed in SEEDS:
        net = O2('m3ed').eval()
        net.load_state_dict(torch.load(f'f4/ce_{seed}/best.pt', map_location='cpu', weights_only=True))
        teachers.append(net)
    preds = []
    for _, b in batches({k:r for k,r in data['train'].items() if (r[-1]==fear).any()}, 'cpu'):
        preds.append(torch.stack([net(b)[b['y']==fear].softmax(-1) for net in teachers]))
    q = torch.cat(preds, dim=1)
    assert q.shape == (3,280,7)
    for k,p in zip(['0','1','42','mean'], [*q, q.mean(0)]):
        report['train_'+k] = dict(on_fear=p.argmax(-1).bincount(minlength=7).tolist(),
                                  mean_probs=p.mean(0).tolist())
        print(k,report['train_'+k])
Path('fear_f4.json').write_text(json.dumps(report, indent=2)+'\n')
