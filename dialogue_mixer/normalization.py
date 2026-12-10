"""Train-fitted, per-feature Z-score statistics for immutable CSS features."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch


MODALITIES = 'tav'


def canonical_modalities(value):
    if (not isinstance(value, str) or any(m not in MODALITIES for m in value)
            or len(set(value)) != len(value)):
        raise ValueError('normalization modalities must be a unique subset of tav')
    return ''.join(m for m in MODALITIES if m in value)


def feature_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _ids_digest(ids):
    return hashlib.sha256(json.dumps(sorted(ids), separators=(',', ':')).encode()).hexdigest()


def _positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


class FeatureZScore:
    """Read-only fitted statistics; physical presence is measured before transform."""

    def __init__(self, path, metadata, sha256):
        self.path, self.metadata, self.sha256 = str(Path(path).resolve()), metadata, sha256
        self._means = {m: torch.tensor(metadata['modalities'][m]['mean'], dtype=torch.float64)
                       for m in MODALITIES}
        self._scales = {m: torch.tensor(metadata['modalities'][m]['std'], dtype=torch.float64)
                        .clamp_min(metadata['epsilon']) for m in MODALITIES}

    @classmethod
    def load(cls, path, dataset=None, feature_sha256=None):
        from .data import INPUT_DIMS
        path = Path(path)
        raw = path.read_bytes()
        try:
            metadata = json.loads(raw)
            name = metadata['dataset']
            if (metadata['format_version'] != 1 or name not in INPUT_DIMS
                    or metadata['input_dims'] != INPUT_DIMS[name]):
                raise ValueError('invalid normalization dataset or input dimensions')
            if dataset is not None and name != dataset:
                raise ValueError('normalization statistics belong to another dataset')
            source = metadata['feature_sha256']
            if not isinstance(source, str) or re.fullmatch('[0-9a-f]{64}', source) is None:
                raise ValueError('invalid normalization source feature hash')
            if feature_sha256 is not None and source != feature_sha256:
                raise ValueError('normalization source feature hash differs')
            _positive_number(metadata['epsilon'], 'epsilon')
            _positive_number(metadata['missing_threshold'], 'missing_threshold')
            ids = metadata['fit_dialogue_ids']
            if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids))
                    or _ids_digest(ids) != metadata['fit_ids_sha256']):
                raise ValueError('invalid normalization fit dialogue IDs or hash')
            if set(metadata['modalities']) != set(MODALITIES):
                raise ValueError('statistics must describe all three modalities')
            for m, width in INPUT_DIMS[name].items():
                stats = metadata['modalities'][m]
                if type(stats['count']) is not int or stats['count'] < 0:
                    raise ValueError('invalid available-modality statistics count')
                mean, std = np.asarray(stats['mean'], dtype=np.float64), np.asarray(stats['std'], dtype=np.float64)
                if (mean.shape != (width,) or std.shape != (width,)
                        or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any()):
                    raise ValueError('invalid normalization mean/std shape or values')
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError('invalid normalization statistics file') from exc
        return cls(path, metadata, hashlib.sha256(raw).hexdigest())

    def transform(self, item, modalities):
        modalities = canonical_modalities(modalities)
        if 'physical_available' in item:
            raise ValueError('normalization expects original raw features, not a repeated transform')
        result = {key: value.clone() if isinstance(value, torch.Tensor) else value
                  for key, value in item.items()}
        presence = []
        for m in MODALITIES:
            value = item[m]
            width = self.metadata['input_dims'][m]
            if value.ndim != 2 or value.size(-1) != width or not torch.isfinite(value).all():
                raise ValueError('invalid raw feature shape or values for normalization')
            present = torch.linalg.vector_norm(value.float(), dim=-1) > self.metadata['missing_threshold']
            presence.append(present)
            if m in modalities:
                transformed = torch.zeros_like(value)
                if present.any():
                    mean = self._means[m].to(value.device)
                    scale = self._scales[m].to(value.device)
                    transformed[present] = ((value[present].double() - mean) / scale).to(value.dtype)
                if not torch.isfinite(transformed).all():
                    raise ValueError('nonfinite standardized feature values')
                result[m] = transformed
        if modalities:
            result['physical_available'] = torch.stack(presence, dim=-1)
        return result


def fit_statistics(dataset, path, fit_dialogue_ids=None, epsilon=1e-6, missing_threshold=1e-6):
    """Fit population moments only on present raw vectors from selected train IDs.

    Missing modalities with no fitting examples use the explicit identity fallback
    mean=0/std=1. Existing statistics files are never overwritten.
    """
    from .data import INPUT_DIMS, _ids
    _positive_number(epsilon, 'epsilon')
    _positive_number(missing_threshold, 'missing_threshold')
    if dataset.split != 'train' or getattr(dataset, 'normalization_modalities', ''):
        raise ValueError('normalization fit requires a raw train dataset')
    selected = list(dataset.dialogue_ids) if fit_dialogue_ids is None else _ids(fit_dialogue_ids, 'train')
    original_train = set(dataset.original_train_dialogue_ids)
    if (not selected or len(set(selected)) != len(selected) or not set(selected) <= original_train
            or not set(selected) <= set(dataset.dialogue_ids)):
        raise ValueError('normalization fit IDs must be a unique nonempty subset of actual and original training IDs')
    selected = [x.item() if isinstance(x, np.generic) else x for x in selected]
    by_id = {dialogue: index for index, dialogue in enumerate(dataset.dialogue_ids)}
    counts = {m: 0 for m in MODALITIES}
    means = {m: np.zeros(width, dtype=np.float64) for m, width in INPUT_DIMS[dataset.dataset].items()}
    moment2 = {m: np.zeros_like(means[m]) for m in MODALITIES}
    # Stable moment merging avoids E[x²]-E[x]² cancellation and sorts IDs so
    # merely reordering a fitting manifest cannot change fitted numbers.
    for dialogue in sorted(selected):
        item = dataset[by_id[dialogue]]
        for m in MODALITIES:
            raw = item[m]
            present = torch.linalg.vector_norm(raw.float(), dim=-1) > missing_threshold
            block = raw[present].double().numpy()
            size = block.shape[0]
            if not size:
                continue
            block_mean = block.mean(axis=0)
            block_moment2 = np.square(block - block_mean).sum(axis=0)
            previous, total = counts[m], counts[m] + size
            delta = block_mean - means[m]
            moment2[m] += block_moment2 + delta * delta * (previous * size / total)
            means[m] += delta * (size / total)
            counts[m] = total
    payload = {
        'format_version': 1, 'dataset': dataset.dataset,
        'feature_path': str(dataset.path.resolve()), 'feature_sha256': feature_digest(dataset.path),
        'input_dims': INPUT_DIMS[dataset.dataset], 'fit_dialogue_ids': selected,
        'fit_ids_sha256': _ids_digest(selected), 'epsilon': float(epsilon),
        'missing_threshold': float(missing_threshold), 'variance_convention': 'population ddof=0',
        'empty_modality_policy': 'identity mean=0/std=1', 'modalities': {
            m: {'count': counts[m], 'mean': means[m].tolist(),
                'std': np.sqrt(np.maximum(moment2[m] / counts[m], 0.)).tolist()
                if counts[m] else np.ones_like(means[m]).tolist()}
            for m in MODALITIES}}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return FeatureZScore.load(destination, dataset=dataset.dataset, feature_sha256=payload['feature_sha256'])
