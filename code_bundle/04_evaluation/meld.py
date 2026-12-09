# Source: vendor/meld/train_erc.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from vendor.meld.multiattn import EvidentialFusionLoss
META_KEYS = {"_dialogue_id", "_utterance_id", "_adj", "_mask"}
from torch import nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import classification_report, f1_score, accuracy_score

# vendor/meld/train_erc.py:238
def prepare_fusion_features(batch_features, feature_extractors=None):
    if not feature_extractors:
        return batch_features
    adj = batch_features.get("_adj")
    mask = batch_features.get("_mask")
    encoded = {}

    with torch.no_grad():
        if adj is not None and mask is not None:
            # Dialogue-level data: extract with graph context, then flatten to utterance-level
            for modality, features in batch_features.items():
                if modality in META_KEYS:
                    continue
                extractor = feature_extractors.get(modality)
                if extractor is None:
                    encoded[modality] = features[mask].contiguous()
                else:
                    feat = extractor.extract_features(features, adj=adj, mask=mask)
                    encoded[modality] = feat[mask].contiguous()
        else:
            # Original utterance-level path
            dia_ids = batch_features.get("_dialogue_id", None)
            utt_ids = batch_features.get("_utterance_id", None)
            for modality, features in batch_features.items():
                if modality in META_KEYS:
                    continue
                extractor = feature_extractors.get(modality)
                if extractor is None:
                    encoded[modality] = features
                else:
                    encoded[modality] = extractor.extract_features(
                        features, dialogue_ids=dia_ids, utterance_ids=utt_ids)
    return encoded


# vendor/meld/train_erc.py:273
def unpack_fusion_output(model_output, return_hidden=False):
    parsed = {
        "main_logits": model_output,
        "aux_logits": None,
        "extra": None,
        "aug_labels": None,
        "fused_hidden": None,
    }
    if not isinstance(model_output, tuple):
        return parsed

    parts = list(model_output)
    if return_hidden and len(parts) >= 3:
        parsed["fused_hidden"] = parts.pop()

    if len(parts) == 4:
        parsed["main_logits"], parsed["aux_logits"], parsed["extra"], parsed["aug_labels"] = parts
    elif len(parts) == 3:
        parsed["main_logits"], parsed["aux_logits"], parsed["extra"] = parts
    elif len(parts) >= 2:
        parsed["main_logits"], parsed["aux_logits"] = parts[:2]
    elif len(parts) == 1:
        parsed["main_logits"] = parts[0]
    return parsed


# vendor/meld/train_erc.py:101
def evaluate_model(
    model, dataloader, device, modality_name, criterion,
    feature_extractors=None, return_outputs=False,
):
    model.eval()
    total_loss, all_labels, all_preds = 0.0, [], []
    all_logits = []
    num_batches = 0

    with torch.no_grad():
        for batch_data in dataloader:
            batch_features, labels = batch_data[:2]
            adj = batch_features.get("_adj")
            mask = batch_features.get("_mask")
            is_dialogue = adj is not None and mask is not None

            if modality_name:
                if modality_name not in batch_features:
                    continue
                x = batch_features[modality_name].to(device)

                if is_dialogue:
                    logits = model(x, adj=adj.to(device), mask=mask.to(device))
                    valid = mask.to(device)
                    logits_flat = logits[valid]
                    labels_flat = labels[valid.cpu()].to(device)
                else:
                    dia = batch_features.get("_dialogue_id", None)
                    utt = batch_features.get("_utterance_id", None)
                    if dia is not None:
                        logits = model(x, dialogue_ids=dia.to(device), utterance_ids=utt.to(device))
                    else:
                        logits = model(x)
                    labels_flat = labels.to(device)
                    logits_flat = logits

                if criterion and hasattr(criterion, "forward") and "teacher_logits" in criterion.forward.__code__.co_varnames:
                    dummy_teacher = torch.zeros_like(logits_flat)
                    prev_alpha = criterion.alpha
                    criterion.alpha = 1.0
                    loss = criterion(logits_flat, dummy_teacher, labels_flat)
                    criterion.alpha = prev_alpha
                    total_loss += loss.item()
                elif criterion:
                    total_loss += criterion(logits_flat, labels_flat).item()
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

                model_features = prepare_fusion_features(batch_features, feature_extractors)
                return_hidden = bool(getattr(criterion, "requires_hidden", False))
                model_output = model(model_features, return_hidden=return_hidden)
                parsed = unpack_fusion_output(model_output, return_hidden=return_hidden)
                logits_flat = parsed["main_logits"]
                aux_logits = parsed["aux_logits"]
                extra = parsed["extra"]
                fused_hidden = parsed["fused_hidden"]

                if is_dialogue:
                    labels_flat = labels[mask.cpu()].to(device)
                else:
                    labels_flat = labels.to(device)

                if criterion:
                    if hasattr(criterion, "forward") and "aux_logits" in criterion.forward.__code__.co_varnames:
                        if aux_logits is not None:
                            if isinstance(criterion, EvidentialFusionLoss):
                                total_loss += criterion(
                                    logits_flat, aux_logits, labels_flat, fused_alpha=extra
                                ).item()
                            else:
                                total_loss += criterion(
                                    logits_flat,
                                    aux_logits,
                                    labels_flat,
                                    contrastive_loss=extra,
                                    fused_hidden=fused_hidden,
                                ).item()
                        else:
                            total_loss += criterion(logits_flat, None, labels_flat).item()
                    else:
                        total_loss += criterion(logits_flat, labels_flat).item()

            preds = torch.argmax(logits_flat, dim=1)
            if return_outputs:
                all_logits.append(logits_flat.detach().cpu())
            all_labels.extend(labels_flat.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            num_batches += 1

    if num_batches == 0:
        empty = (0.0, 0.0, 0.0)
        if return_outputs:
            return (*empty, torch.empty(0), torch.empty(0, dtype=torch.long))
        return empty

    avg_loss = total_loss / num_batches if criterion else 0.0
    f1 = f1_score(all_labels, all_preds, average="weighted")
    acc = np.mean(np.array(all_labels) == np.array(all_preds))

    if return_outputs:
        return (
            avg_loss,
            f1,
            acc,
            torch.cat(all_logits),
            torch.tensor(all_labels, dtype=torch.long),
        )
    return avg_loss, f1, acc

