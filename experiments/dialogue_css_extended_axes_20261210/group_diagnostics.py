"""Replay a signed-group model and measure learned matrices and M-update magnitude.

This program evaluates a saved checkpoint; it never updates model parameters.
Output norms quantify activations, not causal importance to classification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _pairwise(vectors):
    flat = vectors.detach().cpu().double().reshape(vectors.shape[0], -1)
    norms = torch.linalg.vector_norm(flat, dim=-1)
    unit = flat / norms.clamp_min(1e-12)[:, None]
    matrix = (unit @ unit.T).clamp(-1, 1)
    mask = torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)
    pairs = matrix[mask]
    return {
        'matrix': matrix.tolist(),
        'zero_vectors': int((norms <= 1e-12).sum()),
        'unique_pair_count': pairs.numel(),
        'mean': pairs.mean().item() if pairs.numel() else None,
        'median': pairs.median().item() if pairs.numel() else None,
        'minimum': pairs.min().item() if pairs.numel() else None,
        'maximum': pairs.max().item() if pairs.numel() else None,
        'population_std': pairs.std(unbiased=False).item() if pairs.numel() else None,
    }


def matrix_diagnostics(weights, initial_weights):
    """Each group uses the same fixed target/source modality ordering."""
    weights = weights.detach().cpu().double()
    initial_weights = initial_weights.detach().cpu().double()
    if weights.ndim != 3 or weights.shape[-2:] != (3, 3) or initial_weights.shape != weights.shape:
        raise ValueError('expected matching [G,3,3] current and initial signed matrices')
    if not torch.isfinite(weights).all() or not torch.isfinite(initial_weights).all():
        raise ValueError('nonfinite group matrix')
    delta = weights - initial_weights
    norm = torch.linalg.vector_norm(weights.flatten(1), dim=-1)
    initial_norm = torch.linalg.vector_norm(initial_weights.flatten(1), dim=-1)
    delta_norm = torch.linalg.vector_norm(delta.flatten(1), dim=-1)
    return {
        'groups': weights.shape[0],
        'modality_order': ['t', 'a', 'v'],
        'matrix_axes': ['group', 'target_modality', 'source_modality'],
        'initial_matrix_sha256_f64': hashlib.sha256(initial_weights[0].contiguous().numpy().tobytes()).hexdigest(),
        'initial_groups_identical': bool(torch.equal(initial_weights, initial_weights[:1].expand_as(initial_weights))),
        'frobenius_norm_per_group': norm.tolist(),
        'initial_frobenius_norm_per_group': initial_norm.tolist(),
        'parameter_update_frobenius_norm_per_group': delta_norm.tolist(),
        'relative_parameter_update_per_group': (delta_norm / initial_norm.clamp_min(1e-12)).tolist(),
        'updated_groups': int((delta_norm > 0).sum()),
        'pairwise_matrix_cosine': _pairwise(weights),
        'pairwise_parameter_update_cosine': _pairwise(delta),
    }


def save_pairwise_archive(blocks, output):
    """Keep exact float64 pairwise matrices in a compact NumPy sidecar."""
    output = Path(output)
    archive = output.with_name(output.stem + '_pairwise.npz')
    if archive.exists():
        raise FileExistsError('use an unused diagnostic archive path')
    arrays = {}
    for block in blocks:
        for name in ('pairwise_matrix_cosine', 'pairwise_parameter_update_cosine'):
            record = block['matrix'][name]
            key = f"block_{block['block']}_{name}"
            arrays[key] = np.asarray(record.pop('matrix'), dtype=np.float64)
            record['archive_array'] = key
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_name('.' + archive.name + '.tmp')
    with temporary.open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(archive)
    return {'filename': archive.name, 'sha256': _digest(archive),
            'dtype': 'float64', 'arrays': {key: list(value.shape) for key, value in arrays.items()}}


class ContributionAccumulator:
    """Sum float64 energies over physically available target feature elements."""

    def __init__(self, groups, width):
        self.groups, self.width = groups, width
        self.update_energy = torch.zeros(groups, dtype=torch.float64)
        self.input_energy = torch.zeros(groups, dtype=torch.float64)
        self.projected_energy = torch.zeros(groups, dtype=torch.float64)
        self.update_energy_by_modality = torch.zeros(groups, 3, dtype=torch.float64)
        self.target_counts = torch.zeros(3, dtype=torch.float64)
        self.calls = 0

    @torch.no_grad()
    def observe(self, module, args):
        value, available = args[:2]
        if not available.dtype == torch.bool or value.shape[2] != 3:
            raise ValueError('expected a three-modality tensor and Boolean availability')
        groups = self.groups
        width = value.shape[-1] // groups
        if width != self.width:
            raise ValueError('inconsistent group width')
        x = module.norm(value) * available.unsqueeze(-1)
        projected = module.value(x).reshape(*value.shape[:2], 3, groups, width).transpose(-3, -2)
        weights = module.mixer.weight.unsqueeze(0) if groups == 1 else module.group_weights
        allowed = (available.unsqueeze(-1) & available.unsqueeze(-2)).unsqueeze(-3)
        route = weights.expand(*value.shape[:2], -1, -1, -1) * allowed
        update = route @ projected
        original = (value * available.unsqueeze(-1)).reshape(*value.shape[:2], 3, groups, width).transpose(-3, -2)
        update64, original64, projected64 = (item.double() for item in (update, original, projected))
        self.update_energy += update64.square().sum((0, 1, 3, 4)).cpu()
        self.input_energy += original64.square().sum((0, 1, 3, 4)).cpu()
        self.projected_energy += projected64.square().sum((0, 1, 3, 4)).cpu()
        self.update_energy_by_modality += update64.square().sum((0, 1, 4)).cpu()
        self.target_counts += available.sum((0, 1)).cpu().double()
        self.calls += 1

    def report(self):
        elements = float(self.target_counts.sum().item() * self.width)
        divisor = max(elements, 1.)
        update_rms = (self.update_energy / divisor).sqrt()
        input_rms = (self.input_energy / divisor).sqrt()
        value_rms = (self.projected_energy / divisor).sqrt()
        per_modality_elements = (self.target_counts * self.width).clamp_min(1.)
        return {
            'batches_observed': self.calls,
            'group_channel_width': self.width,
            'active_target_modality_counts': self.target_counts.long().tolist(),
            'active_feature_elements_per_group': int(elements),
            'm_residual_update_rms_per_group': update_rms.tolist(),
            'pre_m_input_rms_per_group': input_rms.tolist(),
            'value_projection_rms_per_group': value_rms.tolist(),
            'residual_to_input_rms_ratio_per_group': (update_rms / input_rms.clamp_min(1e-12)).tolist(),
            'm_residual_update_rms_per_group_and_target_modality':
                (self.update_energy_by_modality / per_modality_elements[None]).sqrt().tolist(),
            'fraction_of_total_m_update_squared_norm_per_group':
                (self.update_energy / self.update_energy.sum().clamp_min(1e-30)).tolist(),
            'meaning': 'Eval-time pre-dropout mathematical W_g V_g activation magnitude; not causal feature importance.',
            'numerical_note': 'The forward implementation may use an algebraically equivalent reference-plus-delta calculation with small floating-point differences.',
        }


def run_diagnostics(code, run, output, device=None):
    code, run, output = Path(code).resolve(), Path(run).resolve(), Path(output).resolve()
    if output.exists() or output.with_name(output.stem + '_pairwise.npz').exists():
        raise FileExistsError('use an unused diagnostic output path')
    sys.path.insert(0, str(code))
    from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
    from dialogue_mixer.model import DialogueMMMixer, MixerConfig
    from dialogue_mixer.train import evaluate, validate_biggpu_devices

    cfg = json.loads((run / 'config.json').read_text())
    proof = json.loads((run / 'verification.json').read_text())
    if proof['state'] != 'verified' or not proof['fresh_prediction_replay_exact']:
        raise ValueError('checkpoint replay must be verified before diagnostic evaluation')
    if json.loads((run / 'status.json').read_text())['state'] != 'complete':
        raise ValueError('training is not complete')
    for name, expected in cfg['source_sha256'].items():
        if _digest(code / 'dialogue_mixer' / name) != expected:
            raise ValueError(f'frozen source mismatch: {name}')
    training = cfg['training']
    if _digest(training['pickle']) != cfg['pickle_sha256']:
        raise ValueError('feature file hash differs from training')
    torch.set_num_threads(training.get('threads', 1))
    random.seed(training['seed']); np.random.seed(training['seed']); torch.manual_seed(training['seed'])
    model = DialogueMMMixer(MixerConfig(**cfg['model']))
    if model.config.modality_mixing_mode != 'static':
        raise ValueError('group diagnostics require signed static modality mixing')
    groups = model.config.static_groups
    if groups not in (1, 16, 256):
        raise ValueError('unsupported signed static group count')
    initial = []
    for block in model.blocks:
        module = block.modality
        weights = module.mixer.weight[None] if groups == 1 else module.group_weights
        if groups > 1 and hasattr(module, 'initial_mixer_weight'):
            reference = module.initial_mixer_weight.unsqueeze(0).expand_as(weights)
        else:
            reference = weights
        initial.append(reference.detach().cpu().clone())
    checkpoint_path = run / 'best_test.pt'
    if _digest(checkpoint_path) != proof['checkpoint_sha256']:
        raise ValueError('selected checkpoint changed after replay verification')
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if checkpoint['config']['model'] != cfg['model'] or checkpoint['epoch'] != proof['selected']['epoch']:
        raise ValueError('checkpoint configuration or selected epoch differs')
    model.load_state_dict(checkpoint['model'], strict=True)
    selected_device = training['device'] if device is None else device
    if selected_device.startswith('cuda'):
        if not os.environ.get('CUDA_VISIBLE_DEVICES'):
            raise ValueError('bind a healthy GPU UUID using CUDA_VISIBLE_DEVICES before evaluation')
        if training.get('server') == 'biggpu':
            inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
            validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'], inventory)
    target_device = torch.device(selected_device)
    model.to(target_device).eval()
    data_options = {}
    normalizer_path = training.get('normalization_stats')
    modalities = training.get('normalization_modalities', '')
    if modalities:
        from dialogue_mixer.normalization import FeatureZScore
        normalizer = FeatureZScore.load(normalizer_path, dataset=training['dataset'], feature_sha256=cfg['pickle_sha256'])
        if cfg.get('normalization', {}).get('sha256') not in (None, normalizer.sha256):
            raise ValueError('normalization file differs from training')
        data_options = dict(normalizer=normalizer, normalization_modalities=modalities)
    dataset = CSSDialogueDataset(training['pickle'], training['dataset'], 'test',
                                 dialogue_ids=training.get('test_ids'), **data_options)
    if dataset.dialogue_ids != cfg['test_dialogue_ids']:
        raise ValueError('test dialogue ordering differs from training replay')
    loader = DataLoader(dataset, batch_size=training['batch_size'], shuffle=False,
                        collate_fn=collate_dialogues)
    accumulators, matrices, handles = [], [], []
    for index, block in enumerate(model.blocks):
        module = block.modality
        weights = module.mixer.weight[None] if groups == 1 else module.group_weights
        if groups > 1 and hasattr(module, 'initial_mixer_weight'):
            reference = module.initial_mixer_weight.unsqueeze(0).expand_as(weights).detach().cpu()
            if not torch.equal(reference, initial[index]):
                raise ValueError('checkpoint static reference differs from reconstructed initialization')
        matrices.append(matrix_diagnostics(weights, initial[index]))
        accumulator = ContributionAccumulator(groups, model.config.dim // groups)
        accumulators.append(accumulator)
        handles.append(module.register_forward_pre_hook(accumulator.observe))
    try:
        replay = evaluate(model, loader, target_device)
    finally:
        for handle in handles:
            handle.remove()
    recorded = json.loads((run / 'best_test_predictions.json').read_text())
    if replay['labels'] != recorded['labels'] or replay['predictions'] != recorded['predictions']:
        raise ValueError('diagnostic replay predictions differ from the selected checkpoint')
    selected = json.loads((run / 'best_test_metrics.json').read_text())
    for metric in ('weighted_f1', 'accuracy', 'macro_f1', 'class_f1'):
        if replay[metric] != selected[metric]:
            raise ValueError(f'diagnostic replay metric differs: {metric}')
    blocks = [dict(block=index, matrix=matrix, output_contributions=accumulator.report())
              for index, (matrix, accumulator) in enumerate(zip(matrices, accumulators))]
    archive = save_pairwise_archive(blocks, output)
    result = {
        'pairwise_archive': archive,
        'state': 'verified', 'diagnostic_prediction_replay_exact': True,
        'source_commit': cfg['source_commit'], 'checkpoint_sha256': proof['checkpoint_sha256'],
        'diagnostic_script_sha256': _digest(__file__), 'dataset': training['dataset'],
        'seed': training['seed'], 'selected_epoch': checkpoint['epoch'],
        'groups': groups, 'device': str(target_device), 'test_samples': len(replay['labels']),
        'test_dialogues': len(dataset), 'normalization_modalities': modalities,
        'metrics': {key: replay[key] for key in ('weighted_f1', 'accuracy', 'macro_f1', 'class_f1')},
        'blocks': blocks,
        'interpretation': 'Group matrix diversity and activation magnitudes are descriptive; they do not prove causal usefulness.',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name('.' + output.name + '.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({'state': result['state'], 'output': str(output), 'groups': groups,
                      'dataset': training['dataset'], 'seed': training['seed'],
                      'diagnostic_prediction_replay_exact': True}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', help='defaults to the original training device; CPU is allowed if replay stays exact')
    args = parser.parse_args()
    run_diagnostics(args.code, args.run, args.output, args.device)


if __name__ == '__main__':
    main()
