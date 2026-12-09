"""Audit existing Run A heads and inference-only entropy substitution; no training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--code', required=True)
p.add_argument('--output', required=True)
p.add_argument('--device', default='cuda:0')
a = p.parse_args()
sys.path.insert(0, a.code)
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from dialogue_mixer import DialogueMMMixer, MixerConfig
from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
import dialogue_mixer.model as model_module
from dialogue_mixer.train import move_batch, validate_biggpu_devices
import os
import subprocess

if a.device.startswith('cuda'):
    validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'], subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'], text=True))
torch.set_num_threads(1)
r = Path(a.run)
cfg = json.loads((r/'config.json').read_text())
assert json.loads((r/'verification.json').read_text())['fresh_prediction_replay_exact']
assert cfg['model']['auxiliary_context'] == 'projection'
assert cfg['model']['separate_auxiliary_mask'] and cfg['class_weights'] is None
for name, digest in cfg['source_sha256'].items():
    assert hashlib.sha256((Path(a.code)/'dialogue_mixer'/name).read_bytes()).hexdigest() == digest
train_cfg = cfg['training']
train = CSSDialogueDataset(train_cfg['pickle'], train_cfg['dataset'], 'train', dialogue_ids=cfg['train_dialogue_ids'])
test = CSSDialogueDataset(train_cfg['pickle'], train_cfg['dataset'], 'test', dialogue_ids=cfg['test_dialogue_ids'])
labels_train = torch.cat([train[i]['labels'] for i in range(len(train))])
classes = len(cfg['classes'])
counts = torch.bincount(labels_train, minlength=classes)
assert counts.tolist() == cfg['train_class_counts'] and (counts > 0).all()
prior = counts.float() / counts.sum()
log_prior = prior.log().to(a.device)
model = DialogueMMMixer(MixerConfig(**cfg['model'])).to(a.device)
checkpoint = torch.load(r/'best_test.pt', map_location='cpu')
model.load_state_dict(checkpoint['model'], strict=True)
model.eval()
loader = DataLoader(test, batch_size=train_cfg['batch_size'], shuffle=False, collate_fn=collate_dialogues)
raw_entropy = model_module.normalized_entropy
stored = json.loads((r/'best_test_predictions.json').read_text())


def correlation(x, y):
    if x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def safe_mean(x):
    return float(x.mean()) if x.size else None


@torch.no_grad()
def evaluate(adjusted=False):
    if adjusted:
        model_module.normalized_entropy = lambda logits: raw_entropy(logits.detach() - log_prior)
    else:
        model_module.normalized_entropy = raw_entropy
    labels, preds, aux, presence, entropies, adjusted_entropies, fusion, routing = [], [], [], [], [], [], [], []
    for batch in loader:
        batch = move_batch(batch, torch.device(a.device))
        out = model(batch)
        valid = out['umask']
        labels.append(batch['labels'][valid].cpu())
        preds.append(out['logits'].argmax(-1)[valid].cpu())
        aux.append(out['aux_logits'][valid].cpu())
        presence.append(out['physical_available'][valid].cpu())
        entropies.append(raw_entropy(out['aux_logits'])[valid].cpu())
        adjusted_entropies.append(raw_entropy(out['aux_logits'] - log_prior)[valid].cpu())
        fusion.append(out['weights'][valid].cpu())
        # Average source mass over layers and physically available target rows.
        source_mass = out['routes'].sum(dim=(0, 3)) / (
            out['routes'].shape[0] * out['available'].sum(-1).clamp_min(1).unsqueeze(-1))
        routing.append(source_mass[valid].cpu())
    y, pred = torch.cat(labels).numpy(), torch.cat(preds).numpy()
    z = torch.cat(aux)
    present = torch.cat(presence)
    h, ah = torch.cat(entropies).numpy(), torch.cat(adjusted_entropies).numpy()
    weights, source = torch.cat(fusion).numpy(), torch.cat(routing).numpy()
    probabilities = F.softmax(z, -1).numpy()
    auxiliary_pred = z.argmax(-1).numpy()
    if not adjusted:
        assert pred.tolist() == stored['predictions'] and y.tolist() == stored['labels']
    result = dict(weighted_f1=float(f1_score(y, pred, average='weighted', zero_division=0)),
                  accuracy=float(accuracy_score(y, pred)),
                  class_f1=f1_score(y,pred,labels=list(range(classes)),average=None,zero_division=0).tolist(),
                  auxiliary=[])
    for index, modality in enumerate(('t','a','v')):
        keep = present[:, index].numpy()
        ym, pm = y[keep], auxiliary_pred[keep, index]
        prob = probabilities[keep, index]
        hm, am = h[keep, index], ah[keep, index]
        correct = pm == ym
        kl = (prob * (np.log(np.maximum(prob, 1e-12)) - prior.log().numpy())).sum(-1)
        majority = int(prior.argmax())
        wrong_majority = (pm == majority) & ~correct
        row = dict(modality=modality, samples=int(keep.sum()),
                   accuracy=float(accuracy_score(ym, pm)),
                   weighted_f1=float(f1_score(ym, pm, average='weighted', zero_division=0)),
                   predicted_majority_fraction=float((pm == majority).mean()),
                   predicted_class_counts=np.bincount(pm,minlength=classes).tolist(),
                   mean_probabilities=prob.mean(0).tolist(),
                   mean_kl_p_to_train_prior=float(kl.mean()),
                   mean_raw_entropy=float(hm.mean()), mean_adjusted_entropy=float(am.mean()),
                   raw_entropy_correct=safe_mean(hm[correct]), raw_entropy_wrong=safe_mean(hm[~correct]),
                   adjusted_entropy_correct=safe_mean(am[correct]), adjusted_entropy_wrong=safe_mean(am[~correct]),
                   raw_entropy_wrong_majority=safe_mean(hm[wrong_majority]),
                   adjusted_entropy_wrong_majority=safe_mean(am[wrong_majority]),
                   mean_fusion_weight=float(weights[keep,index].mean()),
                   mean_routing_source_mass=float(source[keep,index].mean()),
                   raw_entropy_fusion_pearson=correlation(hm,weights[keep,index]),
                   raw_entropy_routing_pearson=correlation(hm,source[keep,index]))
        if 0 < correct.sum() < len(correct):
            row.update(raw_entropy_correctness_auc=float(roc_auc_score(correct,-hm)),
                       adjusted_entropy_correctness_auc=float(roc_auc_score(correct,-am)))
        result['auxiliary'].append(row)
    pair = present[:,0].numpy() & present[:,1].numpy() & present[:,2].numpy()
    result['all_observed_samples'] = int(pair.sum())
    result['raw_entropy_audio_below_text_fraction'] = safe_mean((h[pair,1] < h[pair,0]).astype(float))
    result['raw_entropy_visual_below_text_fraction'] = safe_mean((h[pair,2] < h[pair,0]).astype(float))
    return result


try:
    raw = evaluate(False)
    adjusted = evaluate(True)
finally:
    model_module.normalized_entropy = raw_entropy
result = dict(dataset=train_cfg['dataset'], run=str(r), frozen_code=str(a.code),
              checkpoint_sha256=hashlib.sha256((r/'best_test.pt').read_bytes()).hexdigest(),
              selected_epoch=checkpoint['epoch'], train_class_counts=counts.tolist(),
              train_prior=prior.tolist(),
              train_prior_entropy=float(raw_entropy(prior.log())),
              train_prior_weight_ratio=float(prior.max()/prior.min()),
              raw_mode=raw, inference_only_prior_adjusted_mode=adjusted,
              protocol='Existing raw-entropy Run A checkpoint; no parameter updates; auxiliary CE unchanged. Adjusted score is inference substitution, not a retrained-model result.')
out = Path(a.output)
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
