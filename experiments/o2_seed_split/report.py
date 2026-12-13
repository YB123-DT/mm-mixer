"""Balanced three-factor decomposition for the 27 fixed Ses05 trajectories."""
import csv
import itertools
import json
import statistics as st
from pathlib import Path

root = Path('results/o2_seed_split')
seeds = (0, 1, 42)
factors = ('init', 'order', 'gpu')


def read(p):
    return json.loads(p.read_text())


def save(name, rows):
    with (root/name).open('w') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def outcomes(h, key):
    x = [100*r[key] for r in h]
    return dict(peak=max(x), epoch=x.index(max(x))+1, window=st.mean(x[19:30]),
                roughness=st.mean(abs(a-b) for a,b in zip(x[19:49],x[20:50])),
                last=x[-1])


def decompose(rows, key):
    mean = st.mean(r[key] for r in rows)
    total = st.pvariance(r[key] for r in rows)
    parts = {}
    result = []
    for n in (1, 2, 3):
        for group in itertools.combinations(factors,n):
            by = {}
            for r in rows:
                by.setdefault(tuple(r[f] for f in group), []).append(r[key])
            assert len(by) == 3**n and all(len(x)==3**(3-n) for x in by.values())
            variance = st.mean((st.mean(v)-mean)**2 for v in by.values())
            parts[group] = variance - sum(v for k,v in parts.items() if set(k)<set(group))
            result.append(dict(metric=key, factors='+'.join(group), percent=100*parts[group]/total,
                               **{str(s):st.mean(by[(s,)]) if n==1 else '' for s in seeds}))
    assert abs(sum(parts.values())-total)<1e-9
    return result


rows = []
order_hashes = {}
for p in sorted((root/'runs').iterdir()):
    if not (p/'verify.json').exists():
        continue
    i,j,k,lr = map(int, p.name.split('-'))
    config = read(p/'config.json')
    a = config['training']
    ref = root.parent/'o2_kdtune/runs'/f'baseline-{i}-3-5-1-100'
    old = read(ref/'config.json')
    for field in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
        assert config[field]==old[field]
    assert a==dict(old['training'],order_seed=j,dropout_seed=k,ema_decay=.9,
                   lr=lr/10000,output=a['output'])
    v = read(p/'verify.json')
    assert v['reloaded'] and v['ema_reloaded'] and v['n']==1623
    h = read(p/'history.json')
    assert [r['epoch'] for r in h]==list(range(1,101))
    hashes = [r['order_hash'] for r in h]
    assert hashes==order_hashes.setdefault(j,hashes)
    assert read(p/'status.json')['state']=='complete'
    raw = outcomes(h,'weighted_f1')
    assert raw['peak']==100*read(p/'best_test_metrics.json')['weighted_f1']
    if i==j==k and lr==3:
        old_h = read(ref/'history.json')
        print('matching epochs', i, sum(a['weighted_f1']==b['weighted_f1'] for a,b in zip(h,old_h)))
    rows.append(dict(init=i,order=j,gpu=k,lr=lr/10000,**raw,
                     **{'ema_'+k:v for k,v in outcomes(h,'ema').items()}))
if not rows:
    raise SystemExit('No reloaded checkpoints yet')
save('scores.csv',rows)
grid = [r for r in rows if r['lr']==.0003]
print(len(rows),'verified')
if len(grid)==27:
    assert len(set(v[-1] for v in order_hashes.values()))==3
    summary = []
    for key in ('peak','window','roughness','ema_peak','ema_window','ema_roughness'):
        summary.extend(decompose(grid,key))
        x = [r[key] for r in grid]
        print(key,round(st.mean(x),3),round(st.stdev(x),3))
    save('effects.csv',summary)
    print('EMA peak wins',sum(r['ema_peak']>r['peak'] for r in grid))
for r in rows:
    if r['init']==r['order']==r['gpu']:
        print(r['init'],r['lr'],round(r['peak'],3),round(r['ema_peak'],3))
