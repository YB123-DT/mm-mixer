"""One projection, two independent O2 stacks, one utterance classifier."""
import copy
import torch
from torch import nn
from experiments.o2_architecture.model import O2


class ParallelO2(O2):
    def __init__(self, dataset, mode):
        dim = 256
        for width in (384, 992):
            if mode in (f'past{width}', f'both{width}'):
                dim = width
                mode = mode.removesuffix(str(width))
                break
        super().__init__(dataset, dim)
        if mode not in ('past','both','ff','fr'):
            raise ValueError(mode)
        self.second = None
        if mode == 'both':
            for block in self.blocks:
                block.temporal.direction = 'both'
        if mode in ('ff','fr'):
            self.second = copy.deepcopy(self.blocks)
            for block in self.second:
                block.temporal.direction = 'past' if mode == 'ff' else 'future'
            self.classifier = nn.Linear(1536, self.classifier.out_features)

    def streams(self, batch):
        x, mask, valid = self.project(batch)
        sp = batch['qmask'].to(x.dtype)
        paths = [self.blocks] if self.second is None else [self.blocks,self.second]
        states = []
        for path in paths:
            h = x
            for block in path:
                h = block(h,mask,sp)
            states.append(h.flatten(2))
        return states,valid

    def forward(self, batch):
        states,valid = self.streams(batch)
        return self.classifier(torch.cat(states,-1)) * valid[...,None]
