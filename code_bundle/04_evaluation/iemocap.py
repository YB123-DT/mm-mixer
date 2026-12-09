# Source: vendor/iemocap/base/train_erc.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import classification_report, f1_score, accuracy_score

# vendor/iemocap/base/train_erc.py:32
def evaluate_model(model, dataloader, device, modality_name, criterion):
    model.eval()
    total_loss, all_labels, all_preds = 0.0, [], []
    num_batches = 0

    with torch.no_grad():
        for batch_features, labels in dataloader:
            if modality_name:
                if modality_name not in batch_features:
                    continue
                x = batch_features[modality_name].to(device)
                logits = model(x)

                if criterion and hasattr(criterion, "forward") and "teacher_logits" in criterion.forward.__code__.co_varnames:
                    dummy_teacher = torch.zeros_like(logits)
                    labels = labels.to(device)
                    prev_alpha = criterion.alpha
                    criterion.alpha = 1.0
                    loss = criterion(logits, dummy_teacher, labels)
                    criterion.alpha = prev_alpha
                    total_loss += loss.item()
                elif criterion:
                    labels = labels.to(device)
                    total_loss += criterion(logits, labels).item()
            else:
                valid_batch = True
                for m in model.modalities:
                    if m not in batch_features:
                        valid_batch = False
                        break
                if not valid_batch:
                    continue

                for m in batch_features:
                    batch_features[m] = batch_features[m].to(device)

                model_output = model(batch_features)

                if isinstance(model_output, tuple):
                    if len(model_output) >= 2:
                        logits, aux_logits = model_output[:2]
                    else:
                        logits = model_output[0]
                else:
                    logits = model_output

                labels = labels.to(device)

                if criterion:
                    if hasattr(criterion, "forward") and "aux_logits" in criterion.forward.__code__.co_varnames:
                        if isinstance(model_output, tuple) and len(model_output) > 1:
                            main_logits, aux_logits = model_output[:2]
                            total_loss += criterion(main_logits, aux_logits, labels).item()
                        else:
                            total_loss += criterion(logits, None, labels).item()
                    else:
                        total_loss += criterion(logits, labels).item()

            preds = torch.argmax(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            num_batches += 1

    if num_batches == 0:
        return 0.0, 0.0, 0.0

    avg_loss = total_loss / num_batches if criterion else 0.0
    f1 = f1_score(all_labels, all_preds, average="weighted")
    acc = np.mean(np.array(all_labels) == np.array(all_preds))

    return avg_loss, f1, acc

