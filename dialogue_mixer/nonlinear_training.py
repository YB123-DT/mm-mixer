"""Give only the zero-initialized nonlinear output matrices a separate LR."""
import math
from numbers import Real
import torch


def make_optimizer(model, *, lr, weight_decay, up_lr_multiplier=1.):
    if (isinstance(up_lr_multiplier, bool) or not isinstance(up_lr_multiplier, Real)
            or not math.isfinite(up_lr_multiplier) or up_lr_multiplier <= 0):
        raise ValueError('nonlinear output LR multiplier must be finite and positive')
    if up_lr_multiplier == 1.:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay), None
    if model.config.m_axis_variant not in ('gelu_residual', 'swiglu_residual'):
        raise ValueError('separate output LR requires a nonlinear M-axis branch')
    chosen = {id(block.modality.up.weight) for block in model.blocks}
    named = list(model.named_parameters())
    output = [p for _, p in named if id(p) in chosen]
    base = [p for _, p in named if id(p) not in chosen]
    policy = dict(multiplier=float(up_lr_multiplier),
                  parameters=[n for n, p in named if id(p) in chosen],
                  parameter_count=sum(p.numel() for p in output),
                  group_names=['base', 'nonlinear_up'],
                  initial_lrs=[lr, lr * up_lr_multiplier],
                  weight_decay=weight_decay)
    optimizer = torch.optim.AdamW([dict(params=base, lr=lr),
                                  dict(params=output, lr=lr * up_lr_multiplier)],
                                 lr=lr, weight_decay=weight_decay)
    return optimizer, policy
