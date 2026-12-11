"""Check a selected run and replay its predictions with a fresh model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--code', required=True)
parser.add_argument('--run', required=True)
args = parser.parse_args()
sys.path.insert(0, args.code)
import torch
from torch.utils.data import DataLoader
from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
from dialogue_mixer.model import DialogueMMMixer, MixerConfig, build_model
from dialogue_mixer.train import evaluate

root = Path(args.run)
config = json.loads((root/'config.json').read_text())
status = json.loads((root/'status.json').read_text())
history = json.loads((root/'history.json').read_text())
selected = json.loads((root/'best_test_metrics.json').read_text())
recorded = json.loads((root/'best_test_predictions.json').read_text())
assert status['state'] == 'complete'
assert len(history) == config['training']['epochs'] == status['epochs']
peak = max(history, key=lambda row: row['weighted_f1'])
assert peak['epoch'] == selected['epoch']
assert peak['weighted_f1'] == selected['weighted_f1']
assert config['selection'] == 'strict_peak_test_wf1'
torch.set_num_threads(1)
checkpoint = torch.load(root/'best_test.pt', map_location='cpu')
assert checkpoint['epoch'] == selected['epoch']
model = build_model(MixerConfig(**config['model']))
model.load_state_dict(checkpoint['model'], strict=True)
for path, expected in config['source_sha256'].items():
    assert hashlib.sha256((Path(args.code)/'dialogue_mixer'/path).read_bytes()).hexdigest() == expected
training = config['training']
effective_ffn_sharing = getattr(model.config, 'ffn_sharing', 'shared')
if 'effective_ffn_sharing' in config:
    assert config['effective_ffn_sharing'] == effective_ffn_sharing
if 'ffn_sharing' in training:
    assert training['ffn_sharing'] == effective_ffn_sharing
assert config['effective_gated_static_m'] is model.config.gated_static_m is training['gated_static_m'] is False
assert config['effective_input_dropout']==model.config.input_dropout==training['input_dropout']==0.
assert config['effective_synergy_mode']==model.config.synergy_mode==training['synergy_mode']
assert config['effective_m_axis_variant']==model.config.m_axis_variant==training['m_axis_variant']
policy=config['effective_mechanism_policy']
assert policy['temporal_mechanism']==model.config.temporal_mechanism==training['temporal_mechanism']
assert policy['speaker_transition']==model.config.speaker_transition==training['speaker_transition']
assert policy['av_classifier_weight_decay']==training['av_classifier_weight_decay']
assert policy['rdrop_alpha']==training['rdrop_alpha']
assert policy['rdrop_shared_modality_mask']==(training['rdrop_alpha']>0)
assert config['parameter_count']==sum(p.numel() for p in model.parameters())
assert all(group['weight_decay']==training['weight_decay'] for group in checkpoint['optimizer']['param_groups'])
schedule_verified = False
if training.get('lr_scheduler', 'none') == 'cosine':
    budget, base_lr = training['epochs'], training['lr']
    assert config['lr_scheduler']['T_max'] == budget
    assert config['lr_scheduler']['eta_min'] == 0
    for row in history:
        epoch = row['epoch']
        expected_applied = base_lr * (1 + math.cos(math.pi * (epoch - 1) / budget)) / 2
        expected_next = base_lr * (1 + math.cos(math.pi * epoch / budget)) / 2
        assert math.isclose(row['learning_rate'], expected_applied, rel_tol=1e-8, abs_tol=1e-12)
        assert math.isclose(row['next_learning_rate'], expected_next, rel_tol=1e-8, abs_tol=1e-12)
    saved_scheduler = checkpoint['scheduler']
    assert saved_scheduler['T_max'] == budget and saved_scheduler['eta_min'] == 0
    assert saved_scheduler['last_epoch'] == selected['epoch']
    chosen_row = next(row for row in history if row['epoch'] == selected['epoch'])
    assert all(math.isclose(group['lr'], rate, rel_tol=1e-8, abs_tol=1e-12)
               for group, rate in zip(checkpoint['optimizer']['param_groups'], chosen_row['next_learning_rates']))
    schedule_verified = True
normalization = config.get('normalization')
preprocessing = {}
normalization_verified = False
if normalization is not None:
    from dialogue_mixer.normalization import FeatureZScore, feature_digest
    assert normalization['modalities'] == training['normalization_modalities']
    assert Path(normalization['path']).resolve() == Path(training['normalization_stats']).resolve()
    assert feature_digest(training['pickle']) == config['pickle_sha256']
    normalizer = FeatureZScore.load(normalization['path'], dataset=training['dataset'],
                                   feature_sha256=config['pickle_sha256'])
    assert normalizer.sha256 == normalization['sha256']
    metadata = normalizer.metadata
    for key in ('dataset', 'feature_sha256', 'fit_dialogue_ids', 'fit_ids_sha256',
                'input_dims', 'epsilon', 'missing_threshold'):
        assert metadata[key] == normalization[key]
    assert metadata['missing_threshold'] == model.config.missing_threshold
    assert {m: metadata['modalities'][m]['count'] for m in ('t', 'a', 'v')} == normalization['counts']
    assert normalization['test_statistics_used'] is False
    assert set(metadata['fit_dialogue_ids']) <= set(config['train_dialogue_ids'])
    assert not set(metadata['fit_dialogue_ids']) & set(config['test_dialogue_ids'])
    preprocessing = dict(normalizer=normalizer, normalization_modalities=normalization['modalities'])
    normalization_verified = True
else:
    assert not training.get('normalization_modalities', '')
data = CSSDialogueDataset(training['pickle'], training['dataset'], 'test',
                          dialogue_ids=training['test_ids'], **preprocessing)
class_weight_verified = False
if 'class_weight_policy' in config:
    # The recorded training subset is authoritative, including an explicit
    # subset that excludes otherwise available CSS training dialogues.
    train_labels = torch.cat([torch.as_tensor(data.labels[d], dtype=torch.long)
                              for d in config['train_dialogue_ids']])
    counts = torch.bincount(train_labels, minlength=model.config.classes)
    assert counts.tolist() == config['train_class_counts']
    power = training.get('class_weight_power')
    policy = config['class_weight_policy']
    if policy == 'train_power_mean_one':
        assert training['class_weight'] is True
        assert isinstance(power, (int, float)) and not isinstance(power, bool)
        assert math.isfinite(power) and power >= 0
        recorded_power = config['class_weight_power']
        assert isinstance(recorded_power, (int, float)) and not isinstance(recorded_power, bool)
        assert math.isfinite(recorded_power) and recorded_power == power
        assert (counts > 0).all()
        # Recompute independently of the loss helper, stably in log space.
        log_counts = counts.double().log()
        relative = (power * (log_counts.min() - log_counts)).exp()
        expected_weights = relative / relative.mean()
    elif training['class_weight']:
        assert policy == 'train_balanced_N_over_Cn'
        assert power is None and config.get('class_weight_power') is None
        assert (counts > 0).all()
        expected_weights = train_labels.numel() / (model.config.classes * counts.float())
    else:
        assert power is None and config.get('class_weight_power') is None
        assert config['class_weights'] is None and policy == 'none'
        assert config.get('class_weight_ratio') is None
    if training['class_weight']:
        weights = torch.tensor(config['class_weights'], dtype=torch.float64)
        assert weights.shape == (model.config.classes,)
        assert torch.isfinite(weights).all() and (weights > 0).all()
        torch.testing.assert_close(weights, expected_weights.double(), rtol=2e-6, atol=1e-7)
        if policy == 'train_power_mean_one':
            assert math.isclose(weights.mean().item(), 1., rel_tol=1e-6, abs_tol=1e-7)
            assert 'class_weight_ratio' in config
        if 'class_weight_ratio' in config:
            assert math.isclose(config['class_weight_ratio'], (weights.max()/weights.min()).item(),
                                rel_tol=2e-6, abs_tol=1e-7)
    class_weight_verified = True
else:
    assert training.get('class_weight_power') is None and config.get('class_weight_power') is None
loader = DataLoader(data, batch_size=training['batch_size'], shuffle=False, collate_fn=collate_dialogues)
model.to(training['device'])
replay = evaluate(model, loader, torch.device(training['device']))
assert replay['labels'] == recorded['labels']
assert replay['predictions'] == recorded['predictions']
assert replay['class_f1'] == selected['class_f1']
for key in ['weighted_f1', 'macro_f1', 'accuracy']:
    assert abs(replay[key] - selected[key]) < 1e-12
result = {'state': 'verified', 'fresh_prediction_replay_exact': True,
          'epochs': len(history), 'test_samples': len(replay['labels']),
          'selected': selected,
          'checkpoint_sha256': hashlib.sha256((root/'best_test.pt').read_bytes()).hexdigest()}
if schedule_verified:
    result['lr_schedule_verified'] = True
if normalization_verified:
    result['normalization_verified'] = True
if class_weight_verified:
    result['class_weight_verified'] = True
# Export the tiny learned modality bases without uploading a full checkpoint.
torch.manual_seed(training['seed'])
initial = build_model(MixerConfig(**config['model']))
learned = []
for index, (block, start) in enumerate(zip(model.blocks, initial.blocks)):
    names = ['mixer', 'down', 'up'] + (['gate'] if config['model']['m_axis_variant'] == 'swiglu_residual' else [])
    matrices = {}
    for name in names:
        weight = getattr(block.modality, name).weight.detach().cpu()
        init = getattr(start.modality, name).weight.detach().cpu()
        matrices[name] = dict(weight=weight.tolist(), norm=weight.norm().item(), initial_norm=init.norm().item(), change_norm=(weight-init).norm().item())
    assert matrices['up']['initial_norm'] == 0 and matrices['up']['norm'] > 0
    assert matrices['mixer']['change_norm'] > 0
    learned.append(dict(block=index, matrices=matrices))
(root/'nonlinear_diagnostics.json').write_text(json.dumps(dict(state='verified', mode=config['model']['m_axis_variant'], blocks=learned), indent=2)+'\n')
result['nonlinear_output_weights_updated'] = True
# The only accelerated parameters must be the two nonlinear output matrices.
policy = config['nonlinear_up_lr_policy']
assert training['nonlinear_up_lr_multiplier'] == policy['multiplier'] == 10.
expected_names = [f'blocks.{i}.modality.up.weight' for i in range(model.config.layers)]
assert policy['parameters'] == expected_names and policy['parameter_count'] == 96
assert policy['group_names'] == ['base', 'nonlinear_up']
assert policy['initial_lrs'] == [training['lr'], training['lr']*10]
assert len(checkpoint['optimizer']['param_groups']) == 2
assert checkpoint['scheduler']['base_lrs'] == policy['initial_lrs']
# Rebuild the exact optimizer grouping and match saved parameter IDs/counts.
from dialogue_mixer.nonlinear_training import make_optimizer
expected_optimizer, expected_policy = make_optimizer(model, lr=training['lr'], weight_decay=training['weight_decay'], up_lr_multiplier=10.)
assert expected_policy == policy
assert [g['params'] for g in expected_optimizer.state_dict()['param_groups']] == [g['params'] for g in checkpoint['optimizer']['param_groups']]
for row in history:
    assert len(row['learning_rates']) == len(row['next_learning_rates']) == 2
    for key in ['learning_rates','next_learning_rates']:
        assert math.isclose(row[key][1],row[key][0]*10,rel_tol=1e-8,abs_tol=1e-12)
    assert row['learning_rates'][0] == row['learning_rate']
    assert row['next_learning_rates'][0] == row['next_learning_rate']
result['nonlinear_up_lr_groups_verified'] = True
(root/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
