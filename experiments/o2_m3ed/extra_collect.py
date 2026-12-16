"""Run in the frozen workspace after all six validation-selected fits finish."""
import json
from pathlib import Path

import numpy as np

audit = json.loads(Path('fast_audit.json').read_text())
assert len(audit) == 8 and all(step['bitwise_equal'] for step in audit)
assert sum(step['reference'] for step in audit) > sum(step['optimized'] for step in audit)
summary = {}
for model in ['dialoguernn', 'ada2i']:
    rows = []
    root = Path('fast' if model == 'ada2i' else 'runs')
    for seed in [0, 1, 42]:
        folder = root / f'{model}_{seed}'
        config = json.loads((folder / 'config.json').read_text())
        if model == 'ada2i':
            orig = Path('runs', folder.name)
            assert json.loads((orig/'config.json').read_text()) == config
            def val_prefix(file):
                return [float(line.split()[3]) for line in file.read_text().splitlines() if line.startswith('ada2i ')]
            slow = val_prefix(Path(f'ada2i.{seed}.log'))
            fast = val_prefix(Path(f'ada2i.{seed}.fast.log'))
            common = min(len(slow), len(fast))
            assert common >= 4 and slow[:common] == fast[:common], (seed, slow, fast)
        assert config['sha256'] == '74bd6668cb8135fd8b0efc32d461d85f57b08f69a837a01b92a74260d5efee2e'
        assert config['args']['causal_history'] and config['seed'] == seed
        assert config['name'] == model and config['selection'] == 'val_wf1'
        result = json.loads((folder / 'metrics.json').read_text())
        assert result['seed'] == seed and result['n'] == 4201
        hist = result.pop('history')
        vals = [v['wf1'] for v in hist]
        assert all(v['n'] == 2821 for v in hist)
        assert result['epoch'] == vals.index(max(vals)) + 1
        assert result['val_wf1'] == max(vals)
        assert len(result['class_f1']) == 7 and np.isfinite(result['class_f1']).all()
        assert len(hist) == config['args']['epochs'] or (
            model == 'ada2i' and len(hist) - result['epoch'] == 20)
        rows.append({**result, 'epochs_trained':len(hist), 'parameters':config['parameters']})
    summary[model] = {'runs':rows}
    for k in ['wf1','acc','class_f1']:
        values = [r[k] for r in rows]
        summary[model][k] = dict(mean=np.mean(values, 0).tolist(), sample_std=np.std(values, 0, ddof=1).tolist())
    print(model, summary[model]['wf1'])
Path('extra_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
