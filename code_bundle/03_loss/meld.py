# Source: vendor/meld/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F

# vendor/meld/multiattn.py:19
class CompositePolyLoss(nn.Module):
    def __init__(self, poly_alpha=1.2, poly_gamma=1.2, ce_weight=None, reduction="mean"):
        super().__init__()
        self.poly_alpha = poly_alpha
        self.poly_gamma = poly_gamma
        self.ce = nn.CrossEntropyLoss(weight=ce_weight, reduction="none")
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = F.softmax(logits, dim=-1)[range(len(targets)), targets] + 1e-7
        focal = (1 - pt) ** self.poly_gamma
        loss = ce_loss + self.poly_alpha * (1 - pt) * focal
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# vendor/meld/multiattn.py:39
class FocalLoss(nn.Module):
    """Proper Focal Loss: FL = -(1-p_t)^gamma * log(p_t).
    Down-weights easy samples (majority class) to focus on hard/tail samples.
    Gradients flow through the focusing factor unlike the old detached re-weighting.
    """
    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            if self.alpha.device != focal_loss.device:
                self.alpha = self.alpha.to(focal_loss.device)
            focal_loss = self.alpha[targets] * focal_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# vendor/meld/multiattn.py:65
class ClassBalancedFocalLoss(FocalLoss):
    """Focal Loss + Class-Balanced re-weighting by effective number of samples.
    beta: 0.9999 (close to 1 = stronger re-weighting), 0.99 (milder).
    samples_per_class: list of sample counts per class in training set.
    """
    def __init__(self, samples_per_class, beta=0.9999, gamma=2.0, reduction="mean"):
        effective_num = 1.0 - np.power(beta, np.array(samples_per_class, dtype=np.float64))
        weights = (1.0 - beta) / (effective_num + 1e-8)
        weights = weights / weights.sum() * len(samples_per_class)
        super().__init__(gamma=gamma, alpha=torch.tensor(weights, dtype=torch.float32),
                         reduction=reduction)


# vendor/meld/multiattn.py:78
class PolyFocalLoss(nn.Module):
    """Poly-Focal Loss: Focal Loss + Poly perturbation term.
    L = -(1-p_t)^gamma * log(p_t) + alpha * (1-p_t)^(gamma+1)
    Combines Focal's hard-sample focusing with PolyLoss's polynomial coefficient tuning.
    Reference: PolyLoss paper (ICLR 2022) applied to Focal Loss base.
    """
    def __init__(self, gamma=2.0, poly_alpha=1.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.poly_alpha = poly_alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)  # pt = softmax(logits)[targets]
        # Focal term: -(1-p_t)^gamma * log(p_t)
        focal_term = (1 - pt) ** self.gamma * ce_loss
        # Poly perturbation: alpha * (1-p_t)^(gamma+1)
        poly_term = self.poly_alpha * (1 - pt) ** (self.gamma + 1)
        loss = focal_term + poly_term
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# vendor/meld/multiattn.py:3064
class MultitaskFusionLoss(nn.Module):
    def __init__(
        self,
        main_weight=0.6,
        aux_weights=None,
        poly_alpha=1.2,
        poly_gamma=1.2,
        ce_weight=None,
        contrastive_weight=0.1,
        loss_type="poly",
        focal_gamma=2.0,
        samples_per_class=None,
        cb_beta=0.9999,
        label_smoothing=0.0,
        aux_focal_weight=0.0,
        aux_focal_gamma=2.0,
        poly_focal_alpha=1.0,
        focal_reweight_gamma=0.0,
        broken_focal_gamma=0.0,
        conflict_reweight_eta=0.0,
        num_classes=None,
        prototype_weight=0.0,
        prototype_temperature=0.7,
        prototype_momentum=0.95,
        confusion_weight=0.0,
        confusion_margin=0.2,
        confusion_topk=2,
        neutral_weight=0.0,
        neutral_margin=0.2,
        neutral_index=0,
        normalize_aux_weights=True,
    ):
        super().__init__()
        self.main_weight = main_weight
        self.contrastive_weight = contrastive_weight
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.aux_focal_weight = aux_focal_weight
        self.aux_focal = None
        if aux_focal_weight > 0:
            self.aux_focal = FocalLoss(gamma=aux_focal_gamma, alpha=None, reduction="mean")
        self.focal_reweight_gamma = focal_reweight_gamma
        self.broken_focal_gamma = broken_focal_gamma
        self.conflict_reweight_eta = conflict_reweight_eta
        self.poly_alpha = poly_alpha
        self.poly_gamma = poly_gamma
        self.num_classes = num_classes
        self.aux_weights = (
            {"t": 0.15, "a": 0.1, "v": 0.05}
            if aux_weights is None else dict(aux_weights)
        )
        aux_sum = sum(self.aux_weights.values())
        if normalize_aux_weights and aux_sum > 0:
            scale = (1 - main_weight) / aux_sum
            self.aux_weights = {k: v * scale for k, v in self.aux_weights.items()}
        if loss_type == "focal":
            self.ce_loss = FocalLoss(gamma=focal_gamma, alpha=ce_weight, reduction="mean")
        elif loss_type == "cb_focal":
            if samples_per_class is None:
                raise ValueError("samples_per_class required for cb_focal loss type")
            self.ce_loss = ClassBalancedFocalLoss(
                samples_per_class=samples_per_class, beta=cb_beta,
                gamma=focal_gamma, reduction="mean"
            )
        elif loss_type == "poly_focal":
            self.ce_loss = PolyFocalLoss(
                gamma=focal_gamma, poly_alpha=poly_focal_alpha, reduction="mean"
            )
        else:
            self.ce_loss = CompositePolyLoss(poly_alpha, poly_gamma, ce_weight, "mean")
        self.prototype_weight = prototype_weight
        self.prototype_temperature = prototype_temperature
        self.prototype_momentum = prototype_momentum
        self.confusion_weight = confusion_weight
        self.confusion_margin = confusion_margin
        self.confusion_topk = confusion_topk
        self.neutral_weight = neutral_weight
        self.neutral_margin = neutral_margin
        self.neutral_index = neutral_index
        self.requires_hidden = prototype_weight > 0 or confusion_weight > 0
        self.register_buffer("class_prototypes", torch.empty(0))
        if num_classes is not None:
            self.register_buffer(
                "prototype_initialized", torch.zeros(num_classes, dtype=torch.bool)
            )
            self.register_buffer(
                "prototype_counts", torch.zeros(num_classes, dtype=torch.long)
            )
        else:
            self.register_buffer("prototype_initialized", torch.zeros(0, dtype=torch.bool))
            self.register_buffer("prototype_counts", torch.zeros(0, dtype=torch.long))
        self._last_task_components = {}

    def _ensure_prototype_state(self, fused_hidden):
        if self.num_classes is None:
            raise ValueError("num_classes is required for task-aware prototype losses")
        if self.class_prototypes.numel() == 0:
            self.class_prototypes = fused_hidden.new_zeros(
                self.num_classes, fused_hidden.size(-1)
            )

    def _update_prototypes(self, fused_hidden, targets):
        if not self.requires_hidden or fused_hidden is None or fused_hidden.numel() == 0:
            return
        self._ensure_prototype_state(fused_hidden)
        with torch.no_grad():
            detached = fused_hidden.detach()
            for cls in targets.unique().tolist():
                cls_mask = targets == cls
                cls_mean = detached[cls_mask].mean(dim=0)
                if self.prototype_initialized[cls]:
                    self.class_prototypes[cls].mul_(self.prototype_momentum).add_(
                        cls_mean, alpha=1.0 - self.prototype_momentum
                    )
                else:
                    self.class_prototypes[cls].copy_(cls_mean)
                    self.prototype_initialized[cls] = True
                self.prototype_counts[cls] += int(cls_mask.sum().item())

    def _compute_prototype_loss(self, fused_hidden, targets):
        if (
            self.prototype_weight <= 0
            or fused_hidden is None
            or fused_hidden.numel() == 0
            or self.class_prototypes.numel() == 0
        ):
            return fused_hidden.new_zeros(()) if fused_hidden is not None else torch.tensor(0.0)

        valid = self.prototype_initialized
        if valid.sum() < 2:
            return fused_hidden.new_zeros(())

        target_valid = valid[targets]
        if not target_valid.any():
            return fused_hidden.new_zeros(())

        feats = F.normalize(fused_hidden[target_valid], dim=-1)
        protos = F.normalize(self.class_prototypes, dim=-1)
        sim = torch.matmul(feats, protos.t()) / self.prototype_temperature
        sim = sim.masked_fill(~valid.unsqueeze(0), -1e4)
        return F.cross_entropy(sim, targets[target_valid])

    def _compute_confusion_loss(self, main_logits, targets):
        if (
            self.confusion_weight <= 0
            or self.class_prototypes.numel() == 0
            or self.prototype_initialized.sum() < 2
        ):
            return main_logits.new_zeros(())

        valid = self.prototype_initialized
        protos = F.normalize(self.class_prototypes[valid], dim=-1)
        full_sim = main_logits.new_full((self.num_classes, self.num_classes), -1.0)
        valid_idx = valid.nonzero(as_tuple=False).squeeze(1)
        proto_sim = torch.matmul(protos, protos.t()).detach()
        full_sim[valid_idx.unsqueeze(1), valid_idx.unsqueeze(0)] = proto_sim

        relation = ((full_sim[targets] + 1.0) * 0.5).clamp_min(0.0)
        relation.scatter_(1, targets.unsqueeze(1), 0.0)
        relation = relation * valid.unsqueeze(0).float()

        if self.confusion_topk and self.confusion_topk > 0:
            topk = min(self.confusion_topk, relation.size(1) - 1)
            if topk > 0:
                top_vals, top_idx = relation.topk(topk, dim=1)
                top_mask = torch.zeros_like(relation)
                top_mask.scatter_(1, top_idx, 1.0)
                relation = relation * top_mask

        relation_sum = relation.sum(dim=1, keepdim=True)
        nonzero_rows = relation_sum.squeeze(1) > 0
        if not nonzero_rows.any():
            return main_logits.new_zeros(())

        weights = torch.zeros_like(relation)
        weights[nonzero_rows] = relation[nonzero_rows] / relation_sum[nonzero_rows].clamp_min(1e-8)
        target_logits = main_logits.gather(1, targets.unsqueeze(1))
        margins = F.relu(self.confusion_margin + main_logits - target_logits)
        target_mask = F.one_hot(targets, num_classes=main_logits.size(1)).float()
        margins = margins * (1.0 - target_mask)
        return (weights * margins).sum(dim=1).mean()

    def _compute_neutral_loss(self, main_logits, targets):
        if (
            self.neutral_weight <= 0
            or self.neutral_index is None
            or self.neutral_index < 0
            or self.neutral_index >= main_logits.size(1)
        ):
            return main_logits.new_zeros(())

        neutral_logits = main_logits[:, self.neutral_index]
        target_logits = main_logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        is_neutral = targets == self.neutral_index
        per_sample = main_logits.new_zeros(targets.size(0))

        if is_neutral.any():
            other_logits = main_logits[is_neutral].clone()
            other_logits[:, self.neutral_index] = -1e4
            strongest_other = other_logits.max(dim=1).values
            per_sample[is_neutral] = F.relu(
                self.neutral_margin + strongest_other - neutral_logits[is_neutral]
            )

        non_neutral = ~is_neutral
        if non_neutral.any():
            per_sample[non_neutral] = F.relu(
                self.neutral_margin + neutral_logits[non_neutral] - target_logits[non_neutral]
            )

        return per_sample.mean()

    def forward(
        self,
        main_logits,
        aux_logits,
        targets,
        contrastive_loss=None,
        fused_alpha=None,
        fused_hidden=None,
    ):
        if aux_logits is None:
            return self.ce_loss(main_logits, targets)

        if self.training and self.requires_hidden and fused_hidden is not None:
            self._update_prototypes(fused_hidden, targets)

        # Per-sample main loss (needed for focal re-weighting)
        if self.focal_reweight_gamma > 0:
            ce_per_sample = F.cross_entropy(main_logits, targets, reduction="none")
            pt = torch.exp(-ce_per_sample)  # softmax prob of target class
            focal_weights = (1 - pt) ** self.focal_reweight_gamma  # NO detach
            if self.conflict_reweight_eta > 0 and aux_logits is not None and len(aux_logits) > 1:
                aux_probs = [F.softmax(logits.detach(), dim=-1) for logits in aux_logits.values()]
                mean_prob = torch.stack(aux_probs, dim=0).mean(dim=0).clamp_min(1e-8)
                conflict = torch.stack(
                    [
                        F.kl_div(
                            mean_prob.log(),
                            prob.clamp_min(1e-8),
                            reduction="none",
                        ).sum(dim=-1)
                        for prob in aux_probs
                    ],
                    dim=0,
                ).mean(dim=0)
                focal_weights = focal_weights * torch.exp(-self.conflict_reweight_eta * conflict)
            # PolyLoss per-sample: CE + alpha * (1-pt)^(poly_gamma+1)
            main_loss_per_sample = ce_per_sample + self.poly_alpha * (1 - pt) ** (self.poly_gamma + 1)
            focal_reweighted = (main_loss_per_sample * focal_weights).mean()
            main_loss = focal_reweighted
        else:
            main_loss = self.ce_loss(main_logits, targets)

        if self.broken_focal_gamma > 0:
            # Original baseline: PolyLoss × (1-p_t)^gamma with .detach()
            pt = F.softmax(main_logits, dim=-1)[range(len(targets)), targets].detach()
            focal_weights = (1 - pt) ** self.broken_focal_gamma
            smoothing = self.label_smoothing if self.label_smoothing > 0 else 0.1
            smoothed_targets = torch.zeros_like(main_logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smoothed_targets = smoothed_targets * (1.0 - smoothing) + smoothing / smoothed_targets.size(1)
            log_probs = F.log_softmax(main_logits, dim=-1)
            smoothed_loss = -(smoothed_targets * log_probs).sum(dim=-1).mean()
            weighted_main_loss = (main_loss * focal_weights).mean() * 0.8 + smoothed_loss * 0.2
        elif self.label_smoothing > 0:
            smoothed_targets = torch.zeros_like(main_logits).scatter_(
                1, targets.unsqueeze(1), 1.0
            )
            smoothed_targets = (
                smoothed_targets * (1.0 - self.label_smoothing)
                + self.label_smoothing / smoothed_targets.size(1)
            )
            log_probs = F.log_softmax(main_logits, dim=-1)
            smoothed_loss = -(smoothed_targets * log_probs).sum(dim=-1).mean()
            weighted_main_loss = main_loss * 0.8 + smoothed_loss * 0.2
        else:
            weighted_main_loss = main_loss

        if self.aux_focal is not None:
            weighted_main_loss = weighted_main_loss + self.aux_focal_weight * self.aux_focal(main_logits, targets)

        # Preserve the historical unit-weighted objective when all configured
        # auxiliary weights are 1.0, while allowing controlled loss-weight
        # experiments to change the contribution of each auxiliary task.
        total_loss = weighted_main_loss
        for m, logits in aux_logits.items():
            if m in self.aux_weights:
                total_loss += self.aux_weights[m] * self.ce_loss(logits, targets)

        if contrastive_loss is not None:
            total_loss += self.contrastive_weight * contrastive_loss

        proto_loss = self._compute_prototype_loss(fused_hidden, targets)
        conf_loss = self._compute_confusion_loss(main_logits, targets)
        neutral_loss = self._compute_neutral_loss(main_logits, targets)

        if self.prototype_weight > 0:
            total_loss += self.prototype_weight * proto_loss
        if self.confusion_weight > 0:
            total_loss += self.confusion_weight * conf_loss
        if self.neutral_weight > 0:
            total_loss += self.neutral_weight * neutral_loss

        self._last_task_components = {
            "proto": float(proto_loss.detach().item()) if proto_loss.numel() else 0.0,
            "conf": float(conf_loss.detach().item()) if conf_loss.numel() else 0.0,
            "neutral": float(neutral_loss.detach().item()) if neutral_loss.numel() else 0.0,
        }

        return total_loss

