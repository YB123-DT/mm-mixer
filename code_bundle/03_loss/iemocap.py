# Source: vendor/iemocap/base/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/iemocap/base/multiattn.py:19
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


# vendor/iemocap/base/multiattn.py:1062
class MultitaskFusionLoss(nn.Module):
    def __init__(
        self,
        main_weight=0.6,
        aux_weights=None,
        poly_alpha=1.2,
        poly_gamma=1.2,
        ce_weight=None,
        use_uncertainty=True,
        contrastive_weight=0.1,
        label_smoothing=0.0,
        focal_gamma=2.5,
        aux_loss_type="poly",
        main_loss_type="poly",
        per_sample_focal=False,
        normalize_aux_weights=True,
    ):
        super().__init__()
        self.main_weight = main_weight
        self.use_uncertainty = use_uncertainty
        self.contrastive_weight = contrastive_weight
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma
        self.aux_loss_type = aux_loss_type
        self.main_loss_type = main_loss_type
        self.per_sample_focal = bool(per_sample_focal)
        self.aux_weights = (
            {"t": 0.15, "a": 0.1, "v": 0.05}
            if aux_weights is None else dict(aux_weights)
        )
        aux_sum = sum(self.aux_weights.values())
        if normalize_aux_weights and aux_sum > 0:
            scale = (1 - main_weight) / aux_sum
            self.aux_weights = {k: v * scale for k, v in self.aux_weights.items()}
        self.ce_loss = CompositePolyLoss(poly_alpha, poly_gamma, ce_weight, "mean")
        self.ce_loss_none = CompositePolyLoss(poly_alpha, poly_gamma, ce_weight, "none")
        self.aux_ce_loss = nn.CrossEntropyLoss(weight=ce_weight)
        self.log_vars = nn.ParameterDict(
            {
                "main": nn.Parameter(torch.zeros(1)),
                **{m: nn.Parameter(torch.zeros(1)) for m in self.aux_weights.keys()},
            }
        )

    def forward(self, main_logits, aux_logits, targets, contrastive_loss=None):
        if aux_logits is None:
            return self.ce_loss(main_logits, targets)

        if self.per_sample_focal:
            if self.main_loss_type == "ce":
                main_loss = F.cross_entropy(main_logits, targets, weight=self.aux_ce_loss.weight,
                                            reduction="none")
            else:
                main_loss = self.ce_loss_none(main_logits, targets)
        else:
            main_loss = self.aux_ce_loss(main_logits, targets) if self.main_loss_type == "ce" else self.ce_loss(main_logits, targets)
        pt = F.softmax(main_logits, dim=-1)[range(len(targets)), targets].detach()
        focal_weights = (1 - pt) ** self.focal_gamma
        weighted_main_loss = (main_loss * focal_weights).mean()
        if self.label_smoothing > 0:
            smoothed_targets = torch.zeros_like(main_logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smoothed_targets = (
                smoothed_targets * (1.0 - self.label_smoothing)
                + self.label_smoothing / smoothed_targets.size(1)
            )
            log_probs = F.log_softmax(main_logits, dim=-1)
            smoothed_loss = -(smoothed_targets * log_probs).sum(dim=-1).mean()
            weighted_main_loss = weighted_main_loss * 0.8 + smoothed_loss * 0.2

        if self.use_uncertainty:
            precision_main = torch.exp(-self.log_vars["main"])
            total_loss = precision_main * (self.main_weight * weighted_main_loss) + self.log_vars["main"]
            for m, logits in aux_logits.items():
                if m in self.aux_weights:
                    mod_loss = self.aux_ce_loss(logits, targets) if self.aux_loss_type == "ce" else self.ce_loss(logits, targets)
                    precision = torch.exp(-self.log_vars[m])
                    total_loss += precision * (self.aux_weights[m] * mod_loss) + self.log_vars[m]
        else:
            total_loss = self.main_weight * weighted_main_loss
            for m, logits in aux_logits.items():
                if m in self.aux_weights:
                    mod_loss = self.aux_ce_loss(logits, targets) if self.aux_loss_type == "ce" else self.ce_loss(logits, targets)
                    total_loss += mod_loss * self.aux_weights[m]

        if contrastive_loss is not None:
            total_loss += self.contrastive_weight * contrastive_loss

        return total_loss

