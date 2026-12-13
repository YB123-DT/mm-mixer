"""Bounded symmetric stretch of P1 with identical initialization."""
import math
import torch
from torch import nn
from .strict import Spectral, rotation

RADII = {'R02': .02, 'R10': .10, 'R30': .30}


class Relaxed(Spectral):
    def __init__(self, dim, policy):
        super().__init__(dim, 'P1')
        self.radius = RADII[policy]
        self.stretch = nn.Parameter(torch.zeros(6))
        self.register_buffer('eye',torch.eye(3))
        self.register_buffer('indices',torch.tensor([[0,3,4],[3,1,5],[4,5,2]]))

    def forward(self, x):
        q = self.base @ rotation(self.left)
        e = self.stretch[self.indices]
        # Same derivative at zero for all radii. Spectral norm <= Frobenius norm.
        e = e * torch.rsqrt(1 + e.square().sum() / self.radius**2)
        return (q @ (self.eye + e)) * (1/math.sqrt(3))


def install(model, config, policy):
    with torch.random.fork_rng(devices=[]):
        for block in model.blocks:
            block.modality.mixer = Relaxed(config.dim, policy)
    return model
