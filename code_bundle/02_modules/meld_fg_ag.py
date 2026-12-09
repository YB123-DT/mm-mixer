# Source: vendor/meld/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/meld/multiattn.py:830
class FeatureGatingModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        gates = self.gate(x)
        return x * gates


# vendor/meld/multiattn.py:889
class AdaptiveFusionGate(nn.Module):
    def __init__(self, fusion_dim, num_modalities, fusion_dropout=0.0):
        super().__init__()
        self.fusion_dim = fusion_dim
        self.num_modalities = num_modalities
        self.fusion_dropout = fusion_dropout
        self.context_net = nn.Sequential(
            nn.Linear(fusion_dim * num_modalities, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Linear(fusion_dim // 2, num_modalities),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, modality_features, bias=None):
        concat_features = torch.cat(modality_features, dim=-1)
        logits = self.context_net(concat_features)
        if bias is not None:
            logits = logits + bias
        weights = self.softmax(logits)
        if self.training and self.fusion_dropout > 0:
            weights = F.dropout(weights, p=self.fusion_dropout)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        fused = torch.zeros_like(modality_features[0])
        for i, feat in enumerate(modality_features):
            fused += feat * weights[:, i].unsqueeze(1)
        return fused, weights

