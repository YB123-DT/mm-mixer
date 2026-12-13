"""Check every Ses05 peak against the original split, schedule and reload audit."""
import csv
import json
import math
import statistics as stats
from pathlib import Path

root = Path('results/o2_kdtune')
seeds = (0, 1, 42)


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    with (root/name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(folder):
    mode, seed, lr, dr, md, epochs = folder.name.split('-')
    ref = read(root.parent/'dialogue_css_block_order_20261211/runs'/f'iemocap_O2_seed{seed}'/'config.json')
    c = read(folder/'config.json')
    for key in ('train_dialogue_ids', 'test_dialogue_ids', 'pickle_sha256'):
        assert c[key] == ref[key]
    changes = dict(dropout=int(dr)/10, modality_dropout=int(md)/10)
    assert c['model'] == dict(ref['model'], **changes)
    changes.update(lr=int(lr)/10000, epochs=int(epochs), output=c['training']['output'],
                   train_ids=c['train_dialogue_ids'], test_ids=c['test_dialogue_ids'])
    assert c['training'] == dict(ref['training'], **changes)
    assert c['training']['selection'] == 'test' and c['distillation']['mode'] == mode
    assert c['parameter_count'] == 2608258 + 4626*(mode != 'baseline')
    assert read(folder/'status.json')['state'] == 'complete'
    v = read(folder/'verify.json')
    assert v['reloaded'] and v['n'] == 1623 and v['mode'] == mode
    h = read(folder/'history.json')
    assert len(h) == int(epochs)
    for i, r in enumerate(h):
        assert r['epoch'] == i+1 and math.isfinite(r['train_loss'])
        assert math.isclose(r['learning_rate'], int(lr)/20000*(1+math.cos(math.pi*i/len(h))))
        if mode != 'baseline':
            scale = {'early': float(i < 10), 'decay': max(0., (19-i)/19)}.get(mode, 1.)
            assert all(abs(w[-1]-scale/(2+scale)) < 1e-6 for w in r['kd_weights'])
    peak = max(h, key=lambda r: r['weighted_f1'])
    b = read(folder/'best_test_metrics.json')
    assert all(b[k] == peak[k] for k in ('epoch', 'weighted_f1', 'accuracy', 'class_f1'))
    return dict(mode=mode, seed=int(seed), lr=changes['lr'], dropout=changes['dropout'],
                mod_dropout=changes['modality_dropout'], epochs=int(epochs), peak=peak['epoch'],
                wf1=peak['weighted_f1']*100, acc=100*peak['accuracy'], macro=100*peak['macro_f1'],
                epoch20=100*h[19]['weighted_f1'], last=100*h[-1]['weighted_f1'],
                **dict(zip(c['classes'], [100*x for x in peak['class_f1']])))


def group(mode, cfg):
    return [data['-'.join(map(str, (mode, s, *cfg)))] for s in seeds]


data = {p.name: audit(p) for p in sorted((root/'runs').iterdir()) if (p/'verify.json').exists()}
save('scores.csv', list(data.values()))
if (root/'steps.json').exists():
    for step in read(root/'steps.json'):
        scores = [stats.mean(x['wf1'] for x in group(step['mode'], cfg))/100 for cfg in step['configs']]
        assert all(math.isclose(a, b) for a, b in zip(scores, step['scores']))
        assert step['chosen'] == step['configs'][scores.index(max(scores))]
        print(step['mode'], step['axis'], [round(s*100, 3) for s in scores], step['chosen'])
if (root/'final.json').exists():
    final = read(root/'final.json')
    rows = []
    for name, mode, cfg in ([(f'K{i}', m, c) for i, (m, c) in enumerate(final.items())] +
                            [('CE@KD', 'baseline', final['kd']), ('KD@CE', 'kd', final['baseline'])]):
        g = group(mode, cfg)
        scores = [x['wf1'] for x in g]
        row = dict(name=name, mode=mode, **{k:g[0][k] for k in ('lr','dropout','mod_dropout','epochs')},
                   **{f'seed{s}':x for s,x in zip(seeds,scores)}, peak_epochs='/'.join(str(x['peak']) for x in g),
                   mean=stats.mean(scores), sample_sd=stats.stdev(scores),
                   **{k:stats.mean(x[k] for x in g) for k in ('acc','macro','epoch20','last')})
        rows.append(row)
        print(*(round(x, 5) if isinstance(x, float) else x for x in row.values()))
    save('summary.csv', rows)
