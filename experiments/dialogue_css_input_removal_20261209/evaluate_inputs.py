"""Evaluate final Run A classifiers with fixed weights and missing input modalities."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--code', required=True)
p.add_argument('--output', required=True)
p.add_argument('--device', default='cuda:0')
a = p.parse_args()
if Path(a.output).exists():
    raise FileExistsError(a.output)
sys.path.insert(0, a.code)
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from dialogue_mixer import DialogueMMMixer, MixerConfig
from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
from dialogue_mixer.train import move_batch, validate_biggpu_devices

torch.set_num_threads(1)
if a.device.startswith('cuda'):
    validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'], subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'], text=True))
r = Path(a.run)
cfg = json.loads((r/'config.json').read_text())
assert json.loads((r/'verification.json').read_text())['fresh_prediction_replay_exact']
for name, digest in cfg['source_sha256'].items():
    assert hashlib.sha256((Path(a.code)/'dialogue_mixer'/name).read_bytes()).hexdigest() == digest
model = DialogueMMMixer(MixerConfig(**cfg['model'])).to(a.device)
checkpoint = torch.load(r/'best_test.pt', map_location='cpu')
model.load_state_dict(checkpoint['model'], strict=True)
model.eval()
training = cfg['training']
data = CSSDialogueDataset(training['pickle'], training['dataset'], 'test', dialogue_ids=cfg['test_dialogue_ids'])
loader = DataLoader(data, batch_size=training['batch_size'], shuffle=False, collate_fn=collate_dialogues)
combinations = ('TAV','TA','TV','AV','T','A','V')
collected = {key:dict(predictions=[], completely_missing_samples=0) for key in combinations}
labels = []


def state_digest():
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


initial_digest = state_digest()
with torch.no_grad():
    for batch in loader:
        batch = move_batch(batch, torch.device(a.device))
        valid = batch['umask']
        labels.extend(batch['labels'][valid].cpu().tolist())
        original_presence = None
        for keep in combinations:
            modified = dict(batch)
            for modality in ('t','a','v'):
                if modality.upper() not in keep:
                    modified[modality] = torch.zeros_like(batch[modality])
            out = model(modified)
            if keep == 'TAV':
                original_presence = out['physical_available']
            keep_mask = torch.tensor([m in keep for m in ('T','A','V')], device=a.device)
            expected = original_presence & keep_mask
            assert torch.equal(out['physical_available'], expected)
            assert torch.equal(out['available'], expected)
            assert out['hidden'][~expected].count_nonzero() == 0
            assert out['weights'][~expected].count_nonzero() == 0
            for route in out['routes']:
                assert route.masked_select((~expected).unsqueeze(-1).expand_as(route)).count_nonzero() == 0
                assert route.masked_select((~expected).unsqueeze(-2).expand_as(route)).count_nonzero() == 0
            collected[keep]['predictions'].extend(out['logits'].argmax(-1)[valid].cpu().tolist())
            collected[keep]['completely_missing_samples'] += int((~expected.any(-1) & valid).sum())
assert state_digest() == initial_digest
recorded = json.loads((r/'best_test_predictions.json').read_text())
assert labels == recorded['labels'] and collected['TAV']['predictions'] == recorded['predictions']
rows = []
for keep, values in collected.items():
    pred = values.pop('predictions')
    assert len(pred) == len(labels)
    rows.append(dict(inputs=keep, test_samples=len(labels), **values,
                     accuracy=float(accuracy_score(labels,pred)),
                     weighted_f1=float(f1_score(labels,pred,average='weighted',zero_division=0)),
                     class_f1=f1_score(labels,pred,labels=list(range(model.config.classes)),average=None,zero_division=0).tolist()))
result = dict(dataset=training['dataset'], run=str(r), code=str(a.code), epoch=checkpoint['epoch'],
              source_commit=cfg['source_commit'], pickle_sha256=cfg['pickle_sha256'],
              checkpoint_sha256=hashlib.sha256((r/'best_test.pt').read_bytes()).hexdigest(),
              original_predictions_exact=True, parameters_unchanged=True, state_sha256=initial_digest,
              protocol='Inference-only raw-feature removal across every utterance in each dialogue; model.eval, original Run A weights, final main classifier, all valid test utterances retained, no retraining or entropy adjustment.',
              rows=rows)
Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
