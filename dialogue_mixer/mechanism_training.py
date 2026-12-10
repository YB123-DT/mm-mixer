"""Slice-specific AdamW shrinkage and masked R-Drop controls."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .loss import dialogue_loss


@torch.no_grad()
def apply_classifier_excess_decay(model, optimizer, target_decay):
    """Apply before AdamW.step: A/V total decay equals target_decay exactly.

    Slices cannot be independent optimizer parameters. Correcting the original
    weight in-place leaves Adam moments and the computed gradient unchanged.
    """
    if (not math.isfinite(target_decay) or target_decay < 0
            or model.config.fusion_mode != "concat"
            or model.config.classifier_head != "linear"):
        raise ValueError("A/V decay requires finite nonnegative decay and concat-linear")
    parameter = model.classifier.weight
    groups = [group for group in optimizer.param_groups
              if any(p is parameter for p in group["params"])]
    if not isinstance(optimizer, torch.optim.AdamW) or len(groups) != 1:
        raise ValueError("expected one AdamW group containing classifier.weight")
    group = groups[0]
    base, lr = group["weight_decay"], group["lr"]
    if target_decay < base or lr * target_decay >= 1 or lr * base >= 1:
        raise ValueError("target decay must be at least base decay and lr*decay below one")
    if parameter.grad is not None:
        parameter[:, model.config.dim:].mul_((1 - lr * target_decay) / (1 - lr * base))


def symmetric_rdrop_kl(logits1, logits2, valid):
    if logits1.shape != logits2.shape or logits1.shape[:-1] != valid.shape or not valid.any():
        raise ValueError("R-Drop requires matching logits and a nonempty valid mask")
    log1 = F.log_softmax(logits1[valid.bool()].float(), dim=-1)
    log2 = F.log_softmax(logits2[valid.bool()].float(), dim=-1)
    return .5 * ((log1.exp() - log2.exp()) * (log1 - log2)).sum(-1).mean()


def rdrop_losses(output1, output2, labels, auxiliary_weight=.3, class_weights=None, alpha=.3):
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("R-Drop alpha must be positive and finite")
    if (not torch.equal(output1["umask"], output2["umask"])
            or not torch.equal(output1["dropped_available"], output2["dropped_available"])):
        raise ValueError("R-Drop passes must share utterances and modality input masks")
    first = dialogue_loss(output1, labels, auxiliary_weight, class_weights)
    second = dialogue_loss(output2, labels, auxiliary_weight, class_weights)
    losses = {key: .5 * (first[key] + second[key]) for key in first}
    kl = symmetric_rdrop_kl(output1["logits"], output2["logits"], output1["umask"])
    losses["loss"] = losses["loss"] + alpha * kl
    losses["rdrop_kl"] = kl
    return losses


def rdrop_forward_pair(model, batch):
    first = model(batch)
    second = model(batch, dropped_available_override=first["dropped_available"])
    return first, second
