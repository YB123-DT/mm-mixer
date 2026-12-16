"""Aggregate verified validation-selected M3ED f4 runs from graphs.py."""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
summary = {}
for model in ['MMGCN', 'MM-DFN', 'M3Net']:
    runs = []
    for seed in (0, 1, 42):
        path = root / {'MMGCN': 'full', 'MM-DFN':'batch', 'M3Net':'main'}[model] / f'{model}_{seed}'
        c = json.loads((path/'config.json').read_text())
        assert c['name'] == model and c['seed'] == seed and c['causal']
        assert c['sha256'] == '74bd6668cb8135fd8b0efc32d461d85f57b08f69a837a01b92a74260d5efee2e'
        m = json.loads((path/'metrics.json').read_text())
        history = m.pop('history')
        assert len(history) == c['epochs'] and m['n'] == 4201 and m['seed'] == seed
        assert m['epoch'] == np.argmax([r['wf1'] for r in history]) + 1
        assert m['val_wf1'] == history[m['epoch']-1]['wf1']
        runs.append(m)
    summary[model] = dict(runs=runs)
    for key in ['wf1', 'acc', 'class_f1']:
        scores = np.array([r[key] for r in runs])
        summary[model][key] = dict(mean=scores.mean(axis=0).tolist(),
                                   std=scores.std(axis=0, ddof=1).tolist())
print(json.dumps(summary, indent=2))
