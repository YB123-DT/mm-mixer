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
from dialogue_mixer.model import DialogueMMMixer, MixerConfig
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
model = DialogueMMMixer(MixerConfig(**config['model']))
model.load_state_dict(checkpoint['model'], strict=True)
for path, expected in config['source_sha256'].items():
    assert hashlib.sha256((Path(args.code)/'dialogue_mixer'/path).read_bytes()).hexdigest() == expected
training = config['training']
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
    assert all(math.isclose(group['lr'], chosen_row['next_learning_rate'], rel_tol=1e-8, abs_tol=1e-12)
               for group in checkpoint['optimizer']['param_groups'])
    schedule_verified = True
data = CSSDialogueDataset(training['pickle'], training['dataset'], 'test', dialogue_ids=training['test_ids'])
if 'class_weight_policy' in config:
    train_labels = torch.cat([torch.as_tensor(data.labels[d], dtype=torch.long)
                              for d in config['train_dialogue_ids']])
    counts = torch.bincount(train_labels, minlength=model.config.classes)
    assert counts.tolist() == config['train_class_counts']
    if training['class_weight']:
        from dialogue_mixer.loss import balanced_class_weights
        expected_weights = balanced_class_weights(train_labels, model.config.classes)
        torch.testing.assert_close(torch.tensor(config['class_weights']), expected_weights)
        assert config['class_weight_policy'] == 'train_balanced_N_over_Cn'
    else:
        assert config['class_weights'] is None and config['class_weight_policy'] == 'none'
loader = DataLoader(data, batch_size=training['batch_size'], shuffle=False, collate_fn=collate_dialogues)
model.to(training['device'])
replay = evaluate(model, loader, torch.device(training['device']))
assert replay['labels'] == recorded['labels']
assert replay['predictions'] == recorded['predictions']
for key in ['weighted_f1', 'macro_f1', 'accuracy']:
    assert abs(replay[key] - selected[key]) < 1e-12
result = {'state': 'verified', 'fresh_prediction_replay_exact': True,
          'epochs': len(history), 'test_samples': len(replay['labels']),
          'selected': selected,
          'checkpoint_sha256': hashlib.sha256((root/'best_test.pt').read_bytes()).hexdigest()}
if schedule_verified:
    result['lr_schedule_verified'] = True
(root/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
