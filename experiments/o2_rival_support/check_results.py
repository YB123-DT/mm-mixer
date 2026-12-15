"""Verify the public tables without requiring data, weights, PyTorch, or a GPU."""
from csv import DictReader
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / 'results' / 'o2_rival_support'
SEEDS = (0, 1, 42)
FOLDS = (1, 2, 3, 4)
DATASETS = ('iemocap', 'f4')


def rows(path):
    with path.open(newline='') as stream:
        return list(DictReader(stream))


def equal(a, b, tol=1e-6):
    assert isclose(float(a), float(b), rel_tol=0, abs_tol=tol), (a, b)


def record(table, key, value):
    assert key not in table, key
    table[key] = value


def training():
    scores = {}
    for batch in ('.', 'panel', 'budget', 'co', 'clear'):
        local = {}
        for row in rows(ROOT / batch / 'competition.csv'):
            d, mode, s = row['dataset'], row['mode'], int(row['seed'])
            key = d, mode, s
            record(local, key, row)
            if key in scores:
                assert mode == 'mean' and scores[key] == row
            scores[key] = row
            assert 1 <= int(row['peak_epoch']) <= (100 if d == 'iemocap' else 50)
            assert 0 <= float(row['peak_acc']) <= 100
            assert 0 <= float(row['peak_wf1']) <= 100
            if d == 'f4':
                assert 1 <= int(row['val_epoch']) <= 50
                assert 0 <= float(row['val_selected_wf1']) <= float(row['peak_wf1']) + 1e-6
            else:
                assert not any(row[k] for k in ('val_epoch', 'val_selected_wf1', 'delta_val'))
        methods = {k[1] for k in local}
        assert 'mean' in methods and set(local) == set(product(DATASETS, methods, SEEDS))
        for (d, _, seed), row in local.items():
            ref = local[d, 'mean', seed]
            equal(row['delta_peak'], float(row['peak_wf1']) - float(ref['peak_wf1']))
            if d == 'f4':
                equal(row['delta_val'], float(row['val_selected_wf1']) - float(ref['val_selected_wf1']))
    return scores


def replay_and_pairs(scores):
    replays = pairs = 0
    for batch in ('.', 'panel', 'paired', 'budget', 'co', 'clear'):
        if batch not in ('.', 'panel'):
            seen = {}
            for row in rows(ROOT / batch / 'replay.csv'):
                ds, mode, sel, s = row['dataset'], row['mode'], row['selection'], int(row['seed'])
                record(seen, (ds, sel, mode, s), row)
                assert int(row['n']) == (1623 if ds == 'iemocap' else 4201)
                ref = scores[ds, mode, s]
                equal(row['wf1'], ref['peak_wf1' if sel == 'peak' else 'val_selected_wf1'])
                if sel == 'peak':
                    equal(row['acc'], ref['peak_acc'])
            methods = {k[2] for k in seen}
            assert 'mean' in methods
            assert set(seen) == {(d, t, m, s) for d, m, s in product(DATASETS, methods, SEEDS)
                                 for t in (('peak', 'val') if d == 'f4' else ('peak',))}
            replays += len(seen)
        contrasts = {}
        for row in rows(ROOT / batch / 'support_paired.csv'):
            ds, a, b = row['dataset'], row['a'], row['b']
            record(contrasts, (ds, a, b), row)
            assert int(row['dialogues']) == (31 if ds == 'iemocap' else 179)
            col = 'val_selected_wf1' if ds == 'f4' else 'peak_wf1'
            d = ds.removesuffix('_peak')
            deltas = []
            for s in SEEDS:
                delta = float(scores[d, a, s][col]) - float(scores[d, b, s][col])
                equal(row[f'seed{s}'], delta)
                deltas.append(delta)
            equal(row['mean'], mean(deltas))
            assert -100 <= float(row['low']) <= float(row['high']) <= 100
        assert contrasts and len(contrasts) == 3 * len({key[1:] for key in contrasts})
        pairs += len(contrasts)
    return replays, pairs


def development():
    runs, hashes = {}, {}
    for r in rows(ROOT / 'cv_runs.csv'):
        m, f, s = r['mode'], int(r['fold']), int(r['seed'])
        assert 1 <= int(r['epoch']) <= 100 and 0 <= float(r['acc']) <= 100
        assert 0 <= float(r['wf1']) <= 100
        h = r['target_hash']
        assert (not h if m == 'ce' else re.fullmatch('[0-9a-f]{64}', h))
        assert hashes.setdefault((m, f), h) == h
        record(runs, (m, f, s), float(r['wf1']))
    summary = {}
    for r in rows(ROOT / 'cv_summary.csv'):
        mode = r['mode']
        record(summary, mode, r)
        wf = [runs[mode, f, s] for f, s in product(FOLDS, SEEDS)]
        base = [runs['mean', f, s] for f, s in product(FOLDS, SEEDS)]
        equal(r['wf1'], mean(wf), 5.01e-6)
        equal(r['gain'], mean(wf) - mean(base), 5.01e-6)
        equal(r['paired_wins'], sum(v > b for v, b in zip(wf, base)))
        assert isfinite(float(r['ci_low'])) and -100 <= float(r['ci_low']) <= float(r['ci_high']) <= 100
        wins = 0
        for f in FOLDS:
            score = mean(runs[mode, f, s] for s in SEEDS)
            equal(r[f'fold{f}'], score, 5.01e-6)
            wins += score > mean(runs['mean', f, s] for s in SEEDS)
        equal(r['folds_won'], wins)
        for s in SEEDS:
            equal(r[f'seed{s}'], mean(runs[mode, f, s] for f in FOLDS), 5.01e-6)
    assert len(summary) == 52 and set(runs) == set(product(summary, FOLDS, SEEDS))
    return len(runs)


def targets():
    seen = {}
    for r in rows(ROOT / 'target_audit.csv'):
        key = r['dataset'], r['mode']
        record(seen, key, r)
        counts = tuple(int(r[k]) for k in ('n', 'no_rival', 'with_rival', 'unmapped'))
        assert counts == {'iemocap': (5810, 1662, 4096, 52), 'f4': (17427, 7177, 10250, 0)}[key[0]]
        assert int(r['lost_top']) + int(r['corrected_top']) <= int(r['changed_top']) <= counts[0]
        assert re.fullmatch('[0-9a-f]{64}', r['target_sha256'])
        if key[1] == 'identity':
            assert int(r['changed_y_prob']) == 0
        if key[1] in ('clearonly', 'clearmean', 'clearrandom'):
            assert int(r['changed_y_prob']) == counts[1]
    assert len(seen) == 24
    for d in DATASETS:
        for k in ('corrected_top', 'lost_top', 'changed_top'):
            assert int(seen[d, 'clearonly'][k]) == sum(int(seen[d, m][k]) for m in ('identity', 'clearmean'))
        equal(seen[d, 'clearonly']['true_prob'], seen[d, 'clearmean']['true_prob'])
    return len(seen)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    all_scores = training()
    nr, npairs = replay_and_pairs(all_scores)
    assert len(all_scores) == 240 and nr == 369
    print(f'{len(all_scores)} distinct full runs, {nr} predictions replayed, '
          f'{npairs} paired contrasts, {development()} development runs, {targets()} target summaries verified')
