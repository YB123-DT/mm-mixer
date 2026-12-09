from __future__ import annotations

import torch
import torch.nn.functional as F


def dialogue_loss(output, labels, auxiliary_weight=0.3):
    """Mean CE over valid utterances plus each utterance's available-modality mean CE."""
    if auxiliary_weight < 0:
        raise ValueError("auxiliary_weight must be nonnegative")
    valid = output["umask"].bool()
    if labels.shape != valid.shape:
        raise ValueError("labels must have shape [B,L]")
    classes = output["logits"].shape[-1]
    if ((labels[valid] < 0) | (labels[valid] >= classes)).any():
        raise ValueError("valid labels outside class range")
    if not valid.any():
        raise ValueError("batch contains no valid utterances")
    main = F.cross_entropy(output["logits"][valid], labels[valid])
    present = output["available"][valid]
    aux_logits = output["aux_logits"][valid]
    targets = labels[valid].unsqueeze(-1).expand(-1, 3)
    # Index first: no padded or missing-modality example enters cross entropy.
    per_modality = aux_logits.sum(-1) * 0
    if present.any():
        per_modality = per_modality.masked_scatter(present, F.cross_entropy(aux_logits[present], targets[present], reduction="none"))
    auxiliary = (per_modality.sum(-1) / present.sum(-1).clamp_min(1)).mean()
    return {"loss": main + auxiliary_weight * auxiliary, "main": main, "auxiliary": auxiliary}
