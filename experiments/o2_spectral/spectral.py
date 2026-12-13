"""Three-axis signed modality operators for causal O2."""
import math
import torch
from torch import nn


def rotation(a):
    # Unit quaternion with positive real component in a local rotation chart.
    x, y, z = a.unbind()
    xx, yy, zz = x*x, y*y, z*z
    xy, yz, zx = x*y, y*z, z*x
    return torch.stack((1+xx-yy-zz, 2*(xy-z), 2*(zx+y),
                        2*(xy+z), 1-xx+yy-zz, 2*(yz-x),
                        2*(zx-y), 2*(yz+x), 1-xx-yy+zz)).view(3,3)/(1+xx+yy+zz)


class Spectral(nn.Module):
    def __init__(self, dim, policy):
        super().__init__()
        self.policy = policy
        self.register_buffer('base', nn.init.orthogonal_(torch.empty(3,3)))
        self.left = nn.Parameter(torch.zeros(3))
        if policy in ('P2','P3'):
            self.right = nn.Parameter(torch.zeros(3))
            self.scale = nn.Parameter(torch.full((3,),1/math.sqrt(3)))
        if policy == 'P3':
            with torch.random.fork_rng(devices=[]):
                self.delta = nn.Linear(3*dim,3,bias=False)
                nn.init.zeros_(self.delta.weight)

    def forward(self,x):
        u = self.base @ rotation(self.left)
        if self.policy == 'P1':
            return u * (1/math.sqrt(3))
        s = self.scale
        if self.policy == 'P3':
            s = s + .1*torch.tanh(self.delta(x.flatten(-2)))
        return (u*s.unsqueeze(-2)) @ rotation(self.right).T


def install(model, config, policy):
    assert policy in ('P0','P1','P2','P3')
    if policy != 'P0':
        with torch.random.fork_rng(devices=[]):
            for block in model.blocks:
                block.modality.mixer = Spectral(config.dim,policy)
    return model
