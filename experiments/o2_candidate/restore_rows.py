"""Recover the older English reference rows from the ERC run logs and baseline archives."""
from pathlib import Path
import json
import re
import numpy as np

root = Path('results')
out = {'iemocap': {}, 'meld': {}}
archive = Path('../05_reproduction/runs/ERC/multiseed_20260723')
for record in json.loads((archive/'three_seed_results.json').read_text()):
    if record['mode'] != 'causal':
        continue
    ds, name = record['dataset'], record['model']
    n = 6 if ds == 'iemocap' else 7
    group = out[ds][name] = []
    for a in record['runs']:
        text = Path(a['source']).read_text()
        reports = list(re.finditer(r'weighted avg\s+([.\d]+)\s+([.\d]+)\s+([.\d]+)', text))
        if name == 'mmgcn':
            selected = reports[-1]
        else:
            selected = min(reports, key=lambda x: abs(float(x[3])*100 - a['wf1']))
            assert abs(float(selected[3])*100-a['wf1']) < .006
        values = re.findall(r'(?m)^\s*\w+\s+[.\d]+\s+[.\d]+\s+([.\d]+)\s+(\d+)', text[:selected.start()][-800:])[-n:]
        f, support = np.array(values, dtype=float).T
        assert sum(support) == (1623 if n == 6 else 2610)
        assert abs(np.average(f, weights=support) - float(selected[3])) < .00012
        group.append(dict(seed=a['seed'], class_f1=(100*f).tolist(), acc=100*float(selected[2]),
                          wf1=100*float(selected[3]), source=a['source'].split('ERC/')[-1]))
base = root/'baselines_20261006'
for r in json.loads((base/'classwise.json').read_text())['runs']:
    if r['model'] == 'ConFilMER':
        run, = [x for x in json.loads((base/'summary.json').read_text())['runs']
                if all(x[k] == r[k] for k in ['model','seed','dataset'])]
        out[r['dataset']].setdefault('confilmer', []).append(dict(
            seed=r['seed'], class_f1=r['class_f1'], acc=run['test']['accuracy'], wf1=run['test']['weighted_f1']))
for path in sorted((root/'replacement_20261007/magtkd/runs').glob('*/result.json')):
    r = json.loads(path.read_text())
    ds = r['dataset']
    order = ('happy sadness neutral anger excited frustrated' if ds == 'iemocap'
             else 'neutral surprise fear sadness joy disgust anger').split()
    f = [r['test']['class_f1'][r['class_names'].index(c)] for c in order]
    out[ds].setdefault('magtkd', []).append(dict(seed=r['seed'], class_f1=f,
                                                acc=r['test']['accuracy'], wf1=r['test']['weighted_f1']))
for ds, models in out.items():
    assert len(models) == 7
    for name, runs in models.items():
        assert len(runs) == len(set(r['seed'] for r in runs)) == 3
        print(ds, name, np.mean([r['wf1'] for r in runs]))
(root/'o2_candidate/restored_rows.json').write_text(json.dumps(out, indent=2)+'\n')
