# Source: vendor/iemocap/structured_cross/model.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/iemocap/structured_cross/model.py:29
class StructuredHighOrderCross(nn.Module):
    """Low-rank pairwise and three-way products over modality-preserving tokens."""

    INTERACTION_NAMES = ("av", "tv", "ta", "tav")

    def __init__(self, dim=256, rank=64, active_interactions=None):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.active_interactions = frozenset(
            self.INTERACTION_NAMES if active_interactions is None else active_interactions
        )
        unknown = self.active_interactions.difference(self.INTERACTION_NAMES)
        if unknown:
            raise ValueError(f"unknown structured interactions: {sorted(unknown)}")
        self.pair_projections = nn.ModuleList(nn.Linear(dim, rank) for _ in range(3))
        self.triple_projections = nn.ModuleList(nn.Linear(dim, rank) for _ in range(3))
        self.output = nn.Linear(4 * rank, dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _interactions(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1:] != (3, self.dim):
            raise ValueError(f"expected exactly three modality tokens of width {self.dim}")
        pair = [projection(tokens[:, index]) for index, projection in enumerate(self.pair_projections)]
        triple = [projection(tokens[:, index]) for index, projection in enumerate(self.triple_projections)]
        interactions = [
            pair[0] * pair[1], pair[0] * pair[2], pair[1] * pair[2],
            triple[0] * triple[1] * triple[2],
        ]
        return [
            value if name in self.active_interactions else torch.zeros_like(value)
            for name, value in zip(self.INTERACTION_NAMES, interactions)
        ]

    def decomposed(self, tokens):
        interactions = self._interactions(tokens)
        weights = self.output.weight.split(self.rank, dim=1)
        # Tokens follow base.modalities == ["v", "a", "t"].
        values = {name: F.linear(value, weight) for name, value, weight in zip(
            ("av", "tv", "ta", "tav"), interactions, weights,
        )}
        values["bias"] = self.output.bias.unsqueeze(0).expand(tokens.shape[0], -1)
        return values

    def forward(self, tokens):
        return self.output(torch.cat(self._interactions(tokens), dim=-1))


# vendor/iemocap/structured_cross/model.py:78
class _ForwardContext:
    residual = None
    components = None
    base_fused = None
    grouped = None
    raw_aux = None


# vendor/iemocap/structured_cross/model.py:119
class CrossResidualIntegrator(nn.Module):
    def __init__(self, base_integrator, context, residual_scale=1., branch_dropout=0.):
        super().__init__()
        self.base_integrator = base_integrator
        self.residual_scale = float(residual_scale)
        self.branch_dropout = float(branch_dropout)
        object.__setattr__(self, "_forward_context", context)

    def forward(self, pooled_flat):
        fused = self.base_integrator(pooled_flat)
        self._forward_context.base_fused = fused
        residual = self._forward_context.residual
        if residual is None:
            raise RuntimeError("structured cross integrator called before token encoder")
        self._forward_context.residual = None
        if self.training and self.branch_dropout > 0:
            residual = torch.nn.functional.dropout(residual, p=self.branch_dropout, training=True)
        return fused + self.residual_scale * residual

