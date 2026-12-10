from __future__ import annotations

import math
from numbers import Real

import torch
import torch.nn.functional as F


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def balanced_class_weights(labels, num_classes):
    """N/(C*n_c) from the supplied training labels only; all classes must occur."""
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    try:
        labels = torch.as_tensor(labels)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("training labels must be integers") from exc
    if labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("training labels must be a nonempty one-dimensional sequence")
    if labels.dtype not in _INTEGER_DTYPES:
        raise ValueError("training labels must be integers")
    if ((labels < 0) | (labels >= num_classes)).any():
        raise ValueError("training labels outside class range")
    counts = torch.bincount(labels.long(), minlength=num_classes).to(torch.float32)
    if (counts == 0).any():
        raise ValueError("every class must occur in the supplied training labels")
    return labels.numel() / (num_classes * counts)


def power_class_weights(labels, num_classes, power):
    """Mean-one ``n_c**(-power)`` weights from the supplied training labels.

    CE still divides by the sum of target weights; class-mean normalization
    fixes the reported vector's scale without adding a loss multiplier.
    """
    if (isinstance(power, bool) or not isinstance(power, Real)
            or not math.isfinite(power) or power < 0):
        raise ValueError("class weight power must be finite and nonnegative")
    # Reuse the original strict integer/range/missing-class validation.
    reference = balanced_class_weights(labels, num_classes)
    if power == 0:
        return torch.ones_like(reference)
    counts = torch.bincount(torch.as_tensor(labels).long(), minlength=num_classes).double()
    log_counts = counts.log()
    relative = (float(power) * (log_counts.min() - log_counts)).exp()
    weights = (relative / relative.mean()).to(reference.dtype)
    if not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("class weight power produces unrepresentable positive weights")
    return weights


def dialogue_loss(output, labels, auxiliary_weight=0.3, class_weights=None):
    """Weighted main CE plus an eligible-modality mean auxiliary CE per utterance.

    Physical auxiliary eligibility is the default; legacy controls use dropout masks.
    Both terms use the same sum-of-target-weights utterance denominator.
    """
    if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
        raise ValueError("auxiliary_weight must be finite and nonnegative")
    valid = output["umask"].bool()
    if valid.ndim != 2 or labels.shape != valid.shape:
        raise ValueError("labels and umask must have shape [B,L]")
    if labels.dtype not in _INTEGER_DTYPES:
        raise ValueError("labels must be integers")
    logits = output["logits"]
    if logits.ndim != 3 or logits.shape[:2] != valid.shape:
        raise ValueError("logits must have shape [B,L,C]")
    classes = logits.shape[-1]
    if not valid.any():
        raise ValueError("batch contains no valid utterances")
    targets = labels[valid].long()
    if ((targets < 0) | (targets >= classes)).any():
        raise ValueError("valid labels outside class range")
    weights = None
    if class_weights is not None:
        weights = torch.as_tensor(class_weights, device=logits.device, dtype=logits.dtype)
        if (weights.shape != (classes,) or not torch.isfinite(weights).all()
                or (weights <= 0).any()):
            raise ValueError("class_weights must be finite, positive, and have shape [C]")

    main = F.cross_entropy(logits[valid], targets, weight=weights)
    if output["aux_logits"] is None or not output.get("auxiliary_supervision", True):
        auxiliary = main * 0
        return {"loss": main, "main": main, "auxiliary": auxiliary}
    physical = output.get("auxiliary_available", output["physical_available"])
    auxiliary_logits = output["aux_logits"]
    if physical.shape != (*valid.shape, 3):
        raise ValueError("physical_available must have shape [B,L,3]")
    if auxiliary_logits.shape != (*valid.shape, 3, classes):
        raise ValueError("aux_logits must have shape [B,L,3,C]")
    present = physical[valid].bool()
    auxiliary_logits = auxiliary_logits[valid]
    expanded_targets = targets.unsqueeze(-1).expand(-1, 3)
    # Missing branches never enter CE; even an all-missing batch retains a zero
    # gradient path to the auxiliary output rather than evaluating bogus logits.
    selected = auxiliary_logits[present]
    per_modality = auxiliary_logits.new_zeros(present.shape) + selected.sum() * 0
    if present.any():
        per_modality = per_modality.masked_scatter(
            present, F.cross_entropy(selected, expanded_targets[present],
                                     weight=weights, reduction="none")
        )
    per_utterance = per_modality.sum(-1) / present.sum(-1).clamp_min(1)
    denominator = weights[targets].sum() if weights is not None else targets.numel()
    auxiliary = per_utterance.sum() / denominator
    return {"loss": main + auxiliary_weight * auxiliary, "main": main, "auxiliary": auxiliary}
