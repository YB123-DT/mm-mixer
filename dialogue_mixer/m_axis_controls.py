"""Separate Value-only, diagonal and cross-only M updates without Softmax."""
import torch
from torch import nn


class NoModalityUpdate(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.dropout = original.dropout

    def forward(self, value, available, uncertainty):
        # Consume the same-shaped dropout draw as the other controls, while
        # removing every M trainable parameter and all M feature computation.
        # This preserves subsequent backbone masks for a matched seed.
        zero = torch.zeros_like(value, memory_format=torch.contiguous_format)
        result = (value + self.dropout(zero)) * available.unsqueeze(-1)
        return result, value.new_zeros(*value.shape[:2], 3, 3)


class _ControlRoute(nn.Module):
    def __init__(self, weight, mode):
        super().__init__()
        self.mode = mode
        if mode == "identity":
            self.register_buffer("fixed_weight", torch.eye(3, dtype=weight.dtype, device=weight.device))
        elif mode == "diagonal":
            self.weight = nn.Parameter(weight.detach().diagonal().clone())
        else:
            self.register_buffer("off_diagonal", ~torch.eye(3, dtype=torch.bool, device=weight.device))
            self.weight = nn.Parameter(weight.detach()[self.off_diagonal].clone())

    def forward(self):
        if self.mode == "identity":
            return self.fixed_weight
        if self.mode == "diagonal":
            return torch.diag(self.weight)
        return self.weight.new_zeros(3, 3).masked_scatter(self.off_diagonal, self.weight)


class ConstrainedModalityUpdate(nn.Module):
    def __init__(self, original, mode):
        super().__init__()
        self.norm = original.norm
        self.mixer = _ControlRoute(original.mixer.weight, mode)
        self.value = original.value
        self.dropout = original.dropout

    def forward(self, value, available, uncertainty):
        x = self.norm(value) * available.unsqueeze(-1)
        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)
        route = self.mixer().expand(*value.shape[:2], 3, 3) * allowed
        update = route @ self.value(x)
        return (value + self.dropout(update)) * available.unsqueeze(-1), route


def make_m_axis_control(original, mode):
    # original has already consumed exactly the full model's initialization
    # draws. Adopt only needed modules/coefficients; discard unused parameters.
    if mode == "none":
        return NoModalityUpdate(original)
    if mode in ("identity", "diagonal", "off_diagonal"):
        return ConstrainedModalityUpdate(original, mode)
    raise ValueError("expected a non-full M-axis control")
