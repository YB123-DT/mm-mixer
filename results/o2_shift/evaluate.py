"""Replay saved O2 decisions. Optional --verify-css reads trusted original pickles."""
from collections import defaultdict
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def verify_css(cfg, rows):
    path = Path(cfg['training']['pickle'])
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == cfg['pickle_sha256']
        stream.seek(0)
        data = pickle.load(stream, encoding='latin1')
    assert list(data[11]) == cfg['test_dialogue_ids']
    for dialogue in data[11]:
        seen = {}
        for i, label in enumerate(data[2][dialogue]):
            speaker = data[1][dialogue][i]
            if not isinstance(speaker, str):
                speaker = tuple(speaker)
                assert sum(speaker) == 1
            row = rows[str(dialogue), i]
            assert int(row['label']) == label
            assert row['previous_same'] == str(seen.get(speaker, ''))
            seen[speaker] = i


def score(dataset, seed, rows):
    run = ROOT / 'dialogue_css_block_order_20261211/runs' / f'{dataset}_O2_seed{seed}'
    cfg = json.loads((run / 'config.json').read_text())
    pred = json.loads((run / 'best_test_predictions.json').read_text())
    assert cfg['model']['causal'] and cfg['model']['block_order'] == 'O2'
    if seed == 0 and '--verify-css' in sys.argv:
        verify_css(cfg, rows)
    order = {str(d): i for i, d in enumerate(cfg['test_dialogue_ids'])}
    keys = sorted(rows, key=lambda k: (order[k[0]], k[1]))
    y = pred['labels']
    p = pred['predictions']
    assert [int(rows[k]['label']) for k in keys] == y and len(p) == len(y)
    result = metrics(dataset, seed, rows, keys, y, p, cfg['classes'])
    assert abs(result['acc']/100 - pred['accuracy']) < 1e-8
    assert abs(result['wf1']/100 - pred['weighted_f1']) < 1e-8
    return result


def metrics(dataset, seed, rows, keys, y, p, classes):
    assert len(keys) == len(y) == len(p)
    assert all(0 <= c < len(classes) for c in p)
    correct = [a == b for a, b in zip(y, p)]
    wf1 = sum(y.count(c)*2*sum(a == b == c for a,b in zip(y,p))/(y.count(c)+p.count(c))
              for c in set(y))/len(y)
    shift, stay, first, old, neutral = [], [], [], [], []
    pairs = defaultdict(list)
    for k, gold, guess, hit in zip(keys, y, p, correct):
        prev = rows[k]['previous_same']
        if not prev:
            first.append(hit)
            continue
        assert 0 <= int(prev) < k[1]
        prior = int(rows[k[0], int(prev)]['label'])
        assert prior == int(rows[k]['previous_same_true'])
        if prior == gold:
            stay.append(hit)
        else:
            pairs[gold].append((prior, guess))
            shift.append(hit)
            old.append(guess == prior)
            neutral.append(guess == prior and classes[prior] == 'neutral')
    # Exact expectation after permuting prior labels within each shift target class.
    expected = sum(sum(a == b for a, _ in group for _, b in group) / len(group)
                   for group in pairs.values())
    return dict(dataset=dataset, seed=seed, n=len(y), first=len(first), shift=len(shift),
                stay=len(stay), wf1=100*wf1, acc=100*mean(correct), shift_acc=100*mean(shift),
                stay_acc=100*mean(stay), her=100*mean(old), shift_errors=shift.count(False),
                matched_null_her=100*expected/len(shift), old_errors=sum(old), neutral_old_errors=sum(neutral))


with (ROOT / 'dialogue_synib_history_20261211/history_cases.csv').open() as file:
    cases = [r for r in csv.DictReader(file) if r['group'] == 'all_test']
if __name__ == '__main__':
    results = []
    for dataset in ('iemocap', 'meld'):
        subset = [r for r in cases if r['dataset'] == dataset]
        rows = {(r['dialogue_id'], int(r['utterance_index'])): r for r in subset}
        assert len(rows) == len(subset)
        scores = [score(dataset, s, rows) for s in (0, 1, 42)]
        results.extend(scores)
        results.append(dict(dataset=dataset, seed='mean', **{
            k: mean(r[k] for r in scores) for k in scores[0] if k not in ('dataset','seed')}))
    with (OUT / 'scores.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        for row in results:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k,v in row.items()})
