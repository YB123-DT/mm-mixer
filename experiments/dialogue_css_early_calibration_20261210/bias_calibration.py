"""CPU-only ranking and fixed decision-bias diagnostics on immutable logits.

The default fits nothing. A test split can never supply calibration labels.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)


BIAS_GRID = (-2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2.)
FIT_SPLITS = ('none', 'train', 'dev', 'holdout')


def _matrix(logits):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError('logits must be finite nonempty [N,C], C>=2')
    return values


def _arrays(logits, labels):
    values, targets = _matrix(logits), np.asarray(labels)
    if targets.ndim != 1 or len(targets) != len(values) or targets.dtype.kind not in 'iu':
        raise ValueError('labels must be an integer vector matching logits')
    if (targets < 0).any() or (targets >= values.shape[1]).any():
        raise ValueError('labels outside class range')
    return values, targets.astype(np.int64, copy=False)


def _names(classes, count):
    names = list(map(str, range(count))) if classes is None else list(classes)
    if len(names) != count or len(set(names)) != count:
        raise ValueError('class names must be unique and match logits width')
    return names


def margin_scores(logits):
    """One-vs-rest margin z_c - max_{k != c} z_k, without a chosen threshold."""
    values = _matrix(logits)
    return np.stack([values[:, c]-np.max(np.delete(values, c, axis=1), axis=1)
                     for c in range(values.shape[1])], axis=1)


def ranking_metrics(logits, labels, classes=None):
    values, targets = _arrays(logits, labels)
    names, margins = _names(classes, values.shape[1]), margin_scores(values)
    rows = []
    for c, name in enumerate(names):
        binary = targets == c
        positives, negatives = int(binary.sum()), int((~binary).sum())
        row = dict(index=c, name=name, support=positives, negatives=negatives,
                   average_precision=float(average_precision_score(binary, margins[:, c])) if positives else None,
                   auroc=float(roc_auc_score(binary, margins[:, c])) if positives and negatives else None)
        if not positives: row['undefined_reason'] = 'no positive samples'
        elif not negatives: row['undefined_reason'] = 'AUROC requires negative samples'
        rows.append(row)
    average = lambda key: float(np.mean([r[key] for r in rows if r[key] is not None])) if any(
        r[key] is not None for r in rows) else None
    return dict(n_samples=len(values), num_classes=values.shape[1],
                score_definition='z_c - max(z_other)', classes=rows,
                macro_average_precision=average('average_precision'), macro_auroc=average('auroc'))


def classification_metrics(logits, labels, classes=None):
    values, targets = _arrays(logits, labels)
    names = _names(classes, values.shape[1]); predicted = values.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predicted, labels=np.arange(len(names)), zero_division=0)
    maximum = values.max(axis=1)
    log_partition = maximum + np.log(np.exp(values-maximum[:, None]).sum(axis=1))
    counts = np.bincount(predicted, minlength=len(names)).tolist()
    return dict(n_samples=len(values), weighted_f1=float(f1_score(
        targets, predicted, average='weighted', zero_division=0)),
        accuracy=float(accuracy_score(targets, predicted)), macro_f1=float(f1.mean()),
        nll=float(np.mean(log_partition-values[np.arange(len(values)), targets])),
        prediction_counts=counts,
        confusion_matrix=confusion_matrix(targets, predicted, labels=np.arange(len(names))).tolist(),
        classes=[dict(index=c, name=name, precision=float(precision[c]), recall=float(recall[c]),
                      f1=float(f1[c]), support=int(support[c]), predicted_count=int(counts[c]))
                 for c, name in enumerate(names)])


def single_class_bias_sweep(logits, labels, classes=None):
    values, targets = _arrays(logits, labels)
    names, reference = _names(classes, values.shape[1]), ranking_metrics(values, targets, classes)
    records = []
    for c, name in enumerate(names):
        for delta in BIAS_GRID:
            shifted = values.copy(); shifted[:, c] += delta
            binary = targets == c; margin = shifted[:, c]-np.max(np.delete(shifted, c, axis=1), axis=1)
            ap = float(average_precision_score(binary, margin)) if binary.any() else None
            auc = float(roc_auc_score(binary, margin)) if binary.any() and (~binary).any() else None
            same = lambda a, b: a == b if a is None or b is None else math.isclose(a, b, abs_tol=1e-12, rel_tol=0.)
            invariant = same(ap, reference['classes'][c]['average_precision']) and same(
                auc, reference['classes'][c]['auroc'])
            records.append(dict(target_class=c, target_name=name, delta=delta,
                                metrics=classification_metrics(shifted, targets, names),
                                target_ranking=dict(average_precision=ap, auroc=auc),
                                target_ranking_invariant=invariant))
    return dict(grid=list(BIAS_GRID), selection='none_fixed_diagnostic_grid',
                intervention='add delta to one class logit only, then argmax',
                interpretation='operating-point sensitivity; never a test-selected model score',
                invariance_scope='only the shifted target class margin; other-class margins may change',
                records=records)


def fit_mean_zero_bias(fit_logits, fit_labels):
    """Fit only supplied fit arrays: mean-zero float64 bias, unweighted NLL.

    Numerical optimizer settings are fixed, with no regularization or grid.
    No test arrays, paths, or metrics are accepted by this function.
    """
    import torch
    import torch.nn.functional as F

    values, targets = _arrays(fit_logits, fit_labels)
    if len(np.unique(targets)) != values.shape[1]:
        raise ValueError('unregularized bias fitting requires every class in the fit split')
    logits = torch.from_numpy(values.copy()); labels = torch.from_numpy(targets.copy())
    raw_bias = torch.zeros(values.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([raw_bias], lr=1., max_iter=200,
                                  tolerance_grad=1e-10, tolerance_change=1e-15,
                                  history_size=100, line_search_fn='strong_wolfe')
    initial = float(F.cross_entropy(logits, labels))

    def objective():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits+raw_bias-raw_bias.mean(), labels)
        if not torch.isfinite(loss): raise FloatingPointError('nonfinite bias-fit NLL')
        loss.backward()
        return loss

    optimizer.step(objective)
    final = objective()
    gradient = float(raw_bias.grad.abs().max())
    bias = (raw_bias-raw_bias.mean()).detach().tolist()
    if float(final.detach()) > initial+1e-10:
        raise RuntimeError('bias optimizer increased its fit objective')
    state = optimizer.state[raw_bias]
    return dict(bias=bias, initial_nll=initial, final_nll=float(final.detach()),
                nll_improvement=initial-float(final.detach()), gradient_infinity_norm=gradient,
                gradient=list(map(float, raw_bias.grad.detach().tolist())),
                converged=gradient <= 1e-8, convergence_check='gradient infinity norm <= 1e-8',
                iterations=int(state.get('n_iter', 0)), function_evaluations=int(state.get('func_evals', 0)),
                max_iterations=200, dtype='float64', objective='unweighted NLL', regularization='none',
                optimizer='LBFGS strong_wolfe', constraint='mean-zero bias',
                numerical_tolerance_grad=1e-10, numerical_tolerance_change=1e-15)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def _load_cache(row, split, metadata):
    entry = row['cache'][split]; path = Path(entry['path'])
    if _sha(path) != entry['sha256']: raise ValueError('logit cache hash mismatch')
    if entry.get('fit_performed') is not False: raise ValueError('require raw, unfitted checkpoint logits')
    with np.load(path, allow_pickle=False) as archive:
        values, targets = _arrays(archive['logits'], archive['labels'])
        dialogue_ids = archive['dialogue_ids'].astype(str)
        positions = archive['positions']
    if values.shape[1] != len(row['classes']) or len(values) != entry['samples']:
        raise ValueError('cache width/sample count mismatch')
    if dialogue_ids.shape != targets.shape or positions.shape != targets.shape or positions.dtype.kind not in 'iu':
        raise ValueError('invalid cached sample indices')
    original = metadata['original_config']
    expected_ids = [str(x) for x in original[f'{split}_dialogue_ids']]
    if [str(x) for x in entry['dialogue_ids']] != expected_ids:
        raise ValueError('cache split IDs differ from original checkpoint configuration')
    if list(dict.fromkeys(dialogue_ids)) != expected_ids:
        raise ValueError('cached rows do not follow declared original split IDs')
    expected_rows, expected_positions = [], []
    for dialogue in expected_ids:
        count = int(np.count_nonzero(dialogue_ids == dialogue))
        expected_rows.extend([dialogue]*count); expected_positions.extend(range(count))
    if list(dialogue_ids) != expected_rows or positions.tolist() != expected_positions:
        raise ValueError('dialogue rows/positions are duplicated, missing, or reordered')
    if 'class_counts' in entry and np.bincount(targets, minlength=values.shape[1]).tolist() != entry['class_counts']:
        raise ValueError('cache class counts mismatch')
    index = [[str(d), int(p), int(y)] for d, p, y in zip(dialogue_ids, positions, targets)]
    index_hash = hashlib.sha256(json.dumps(index, separators=(',', ':')).encode()).hexdigest()
    return dict(logits=values, labels=targets, dialogue_ids=set(dialogue_ids), sample_index_sha256=index_hash)


def evaluate_cache_run(row, fit_split='none'):
    if fit_split not in FIT_SPLITS: raise ValueError('test cannot be a calibration fit split')
    metadata_path = Path(row['metadata_path']); metadata = json.loads(metadata_path.read_text())
    original = metadata['original_config']
    loaded = {split: _load_cache(row, split, metadata) for split in ('train', 'test')}
    if loaded['train']['dialogue_ids'] & loaded['test']['dialogue_ids']:
        raise ValueError('train/test cached dialogue overlap')
    if not row['cache']['train']['seen_by_checkpoint'] or row['cache']['test']['seen_by_checkpoint']:
        raise ValueError('inconsistent gradient-exposure labels for train/test')
    fit = dict(performed=False, source='none')
    if fit_split != 'none':
        if fit_split not in row['cache']: raise ValueError('requested fit split has no declared cache')
        data = loaded.get(fit_split) or _load_cache(row, fit_split, metadata)
        seen = bool(row['cache'][fit_split]['seen_by_checkpoint'])
        fit_ids = data['dialogue_ids']
        training_ids = {str(x) for x in original['train_dialogue_ids']}
        if fit_ids & loaded['test']['dialogue_ids']:
            raise ValueError('calibration fit IDs overlap the original test split')
        if seen and not fit_ids <= training_ids:
            raise ValueError('gradient-seen fit IDs must be a subset of original training IDs')
        if not seen and fit_ids & training_ids:
            raise ValueError('declared unseen calibration IDs overlap original training data')
        fit = dict(performed=True, source=fit_split, seen_by_checkpoint=seen,
                   interpretation='in_sample_diagnostic_only' if seen else 'fixed_fit_split_calibration',
                   fit_cache_sha256=row['cache'][fit_split]['sha256'],
                   **fit_mean_zero_bias(data['logits'], data['labels']))
    splits = {}
    for split, data in loaded.items():
        values, targets = data['logits'], data['labels']
        splits[split] = dict(
            samples=len(values), cache_sha256=row['cache'][split]['sha256'],
            sample_index_sha256=data['sample_index_sha256'],
            seen_by_checkpoint=bool(row['cache'][split]['seen_by_checkpoint']),
            used_for_checkpoint_selection=bool(row['cache'][split].get(
                'used_for_checkpoint_selection', split == 'test' and 'test' in original.get('selection', ''))),
            ranking=ranking_metrics(values, targets, row['classes']),
            baseline_metrics=classification_metrics(values, targets, row['classes']),
            single_class_bias_sweep=single_class_bias_sweep(values, targets, row['classes']))
        if fit['performed']:
            splits[split]['bias_calibrated_metrics'] = classification_metrics(
                values+np.asarray(fit['bias']), targets, row['classes'])
    return {**{key: row[key] for key in ('id', 'dataset', 'model', 'seed', 'classes', 'checkpoint')},
            'metadata_path': str(metadata_path), 'metadata_sha256': _sha(metadata_path),
            'checkpoint_selection': original.get('selection'),
            'seen_by_checkpoint_meaning': 'gradient-exposed optimizer data; selection exposure is separate',
            'fit': fit, 'splits': splits}


def paired_model_comparisons(reports):
    """Same seed, same samples: compare margins and PR points, not mechanisms."""
    canonical = lambda name: name.lower().replace('-', '_')
    index = {(r['dataset'], r['seed'], canonical(r['model'])): r for r in reports}
    if len(index) != len(reports): raise ValueError('duplicate model/dataset/seed report')
    pairs = []
    for dataset, seed in sorted({(r['dataset'], r['seed']) for r in reports}):
        left, right = index.get((dataset, seed, 't3a')), index.get((dataset, seed, 'f1_linear'))
        if left is None or right is None: continue
        if left['classes'] != right['classes']: raise ValueError('paired class order differs')
        for split in ('train', 'test'):
            a, b = left['splits'][split], right['splits'][split]
            if a['sample_index_sha256'] != b['sample_index_sha256']:
                raise ValueError('paired models use different samples or labels')
            metrics = ('weighted_f1', 'accuracy', 'macro_f1')
            row = dict(dataset=dataset, seed=seed, split=split, left='T3a', right='F1_linear',
                       metric_delta_pp={key: 100*(a['baseline_metrics'][key]-b['baseline_metrics'][key]) for key in metrics},
                       classes=[], fixed_bias_points=[])
            for c, name in enumerate(left['classes']):
                first = dict(a['ranking']['classes'][c], **a['baseline_metrics']['classes'][c])
                second = dict(b['ranking']['classes'][c], **b['baseline_metrics']['classes'][c])
                delta = {key: None if first[key] is None or second[key] is None else 100*(first[key]-second[key])
                         for key in ('average_precision', 'auroc', 'precision', 'recall', 'f1')}
                row['classes'].append(dict(name=name, left=first, right=second, delta_pp=delta))
            for first, second in zip(a['single_class_bias_sweep']['records'], b['single_class_bias_sweep']['records']):
                if (first['target_class'], first['delta']) != (second['target_class'], second['delta']):
                    raise ValueError('paired bias grids differ')
                c = first['target_class']
                row['fixed_bias_points'].append(dict(target_class=c, delta=first['delta'],
                    left=first['metrics']['classes'][c], right=second['metrics']['classes'][c]))
            pairs.append(row)
    return pairs


def _worker(task):
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if task[1] != 'none':
        import torch
        torch.set_num_threads(1)
    return evaluate_cache_run(*task)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fit-split', choices=FIT_SPLITS, default='none')
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    manifest_path, destination = Path(args.manifest).resolve(), Path(args.output).resolve()
    if destination.exists() and any(destination.iterdir()): raise FileExistsError('use an empty report directory')
    manifest = json.loads(manifest_path.read_text()); rows = manifest['runs']
    if not rows or len({r['id'] for r in rows}) != len(rows): raise ValueError('manifest IDs must be nonempty and unique')
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', r['id']) for r in rows): raise ValueError('unsafe run ID')
    destination.mkdir(parents=True, exist_ok=True)
    request = dict(manifest_path=str(manifest_path), manifest_sha256=_sha(manifest_path),
                   fit_split=args.fit_split, workers=args.workers, device='cpu', bias_grid=list(BIAS_GRID),
                   script_sha256=_sha(__file__), checkpoint_mutation=False, test_bias_selection=False)
    (destination/'request.json').write_text(json.dumps(request, indent=2)+'\n')
    tasks = [(row, args.fit_split) for row in rows]
    if args.workers == 1: reports = list(map(_worker, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            reports = list(pool.map(_worker, tasks))
    for report in reports:
        (destination/(report['id']+'.json')).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    summary = dict(state='complete', request=request, reports=[r['id'] for r in reports],
                   paired_comparisons=paired_model_comparisons(reports),
                   limitations=[
                       'Fixed sweeps describe operating points; no test-best delta is selected.',
                       'Single-class offset preserves only that class margin ranking.',
                       'Other-class offsets can change the competing max and margin ranking.',
                       'Cross-model AP/AUROC differences are not proof of a pure representation mechanism.',
                       'Train-fitted bias is an in-sample diagnostic; test also served checkpoint selection.'])
    (destination/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(state='complete', runs=len(reports), fit_split=args.fit_split,
                          paired_comparisons=len(summary['paired_comparisons']), output=str(destination))))


if __name__ == '__main__':
    main()
