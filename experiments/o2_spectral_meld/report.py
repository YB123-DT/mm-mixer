"""Compare MELD peak WF1 and matched class scores using original O2 seeds."""
import csv
import json
import statistics as st
from pathlib import Path

root = Path('results/o2_spectral_meld')
old = root.parent/'dialogue_css_block_order_20261211/runs'
seeds = (0, 1, 42, 43, 44, 45)


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    with (root/name).open('w') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def audit(seed, policy):
    reused = policy == 'P0' and seed in seeds[:3]
    p = old/f'meld_O2_seed{seed}' if reused else root/'runs'/f'{seed}-{policy}'
    c = read(p/'config.json')
    ref = read(old/'meld_O2_seed0/config.json')
    for key in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256',
                'classes','train_class_counts'):
        assert c[key] == ref[key], key
    assert c['parameter_count'] == 2278271 - 12*(policy == 'P1')
    expected = dict(ref['training'], seed=seed, output=c['training']['output'])
    if reused:
        v = read(p/'verification.json')
        assert v['test_samples']==2610 and v['fresh_prediction_replay_exact']
    else:
        expected.update(policy=policy,train_ids=c['train_dialogue_ids'],test_ids=c['test_dialogue_ids'])
        v = read(p/'verify.json')
        assert v['n']==2610 and v['reloaded'] and read(p/'status.json')['state']=='complete'
    assert c['training'] == expected
    h = read(p/'history.json')
    assert [r['epoch'] for r in h] == list(range(1,51))
    best = max(h,key=lambda r:r['weighted_f1'])
    b = read(p/'best_test_metrics.json')
    assert all(b[k]==best[k] for k in ('epoch','weighted_f1','accuracy','macro_f1','class_f1'))
    row = dict(seed=seed,policy=policy,epoch=b['epoch'],wf1=100*b['weighted_f1'],
               acc=100*b['accuracy'],macro=100*b['macro_f1'],
               window10_20=100*st.mean(r['weighted_f1'] for r in h[9:20]),
               **dict(zip(c['classes'],[100*v for v in b['class_f1']])))
    return row,h


rows = []
for seed in seeds:
    a,h = audit(seed,'P0')
    b,g = audit(seed,'P1')
    assert all(x['learning_rate']==y['learning_rate'] for x,y in zip(h,g))
    if seed in seeds[3:]:
        assert all(x['order_hash']==y['order_hash'] for x,y in zip(h,g))
    rows.extend([a,b])
    print(seed,*(round(v,4) for v in (a['wf1'],b['wf1'],b['wf1']-a['wf1'])),a['epoch'],b['epoch'])
save('scores.csv',rows)
summary = []
for group in (seeds[:3],seeds[3:],seeds):
    for policy in ('P0','P1'):
        subset = [r for r in rows if r['seed'] in group and r['policy']==policy]
        summary.append(dict(seeds='/'.join(map(str,group)),policy=policy,
                            sd=st.stdev(r['wf1'] for r in subset),
                            **{k:st.mean(r[k] for r in subset) for k in list(rows[0])[3:]}))
        print(*(round(v,4) if isinstance(v,float) else v for v in summary[-1].values()))
save('summary.csv',summary)
