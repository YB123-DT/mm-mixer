# Source: mm_mixer_final/artifacts.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
from typing import Any, Sequence
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# mm_mixer_final/artifacts.py:22
def classification_metrics(
    logits: torch.Tensor, labels: torch.Tensor, class_names: Sequence[str]
) -> dict[str, Any]:
    predictions = logits.argmax(dim=-1)
    y_true = labels.detach().cpu().numpy()
    y_pred = predictions.detach().cpu().numpy()
    labels_index = list(range(len(class_names)))
    _, _, class_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_index, zero_division=0
    )
    return {
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "class_f1": {
            name: float(value) for name, value in zip(class_names, class_f1)
        },
        "support": {
            name: int(value) for name, value in zip(class_names, support)
        },
    }

