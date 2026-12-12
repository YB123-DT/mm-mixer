"""Training-only objectives for the unweighted O2 linear classifier."""
import torch
import torch.nn.functional as F


def nearest(logits, weight):
    pred = logits.argmax(1)
    # Only C x C distances are needed for the whole batch.
    norm = torch.cdist(weight, weight, compute_mode="donot_use_mm_for_euclid_dist")
    gap = logits.gather(1, pred[:, None]) - logits
    distances = gap.abs() / (norm[pred] + 1e-8)
    distances = distances.scatter(1, pred[:, None], float("inf"))
    return distances.min(1).values


def objective(z, y, weight, prior, policy, epoch):
    if policy['method'] == 'LA':
        return F.cross_entropy(z + policy['tau'] * prior.log(), y)
    ce = F.cross_entropy(z, y)
    if policy['method'] == 'CE' or epoch <= policy['warmup']:
        return ce
    d = nearest(z, weight)
    ok = z.argmax(1) == y
    correct = ((policy['hi'] - d).relu().square() * ok).sum() / ok.sum().clamp_min(1)
    wrong = ((d - policy['lo']).relu().square() * ~ok).sum() / (~ok).sum().clamp_min(1)
    progress = (epoch-policy['warmup']-1) / (policy['epochs']-policy['warmup']-1)
    return ce + policy['lambda_correct'] * correct + (2. + progress) * wrong
