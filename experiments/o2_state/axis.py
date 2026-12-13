"""W2 retains intra-speaker attention. W3 uses only the speaker filter."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from dialogue_mixer.model import DialogueMMMixer, masked_softmax
from speaker_state import SpeakerFilter, WIDTH


class StateAxis(nn.Module):
    def __init__(self, old, d, variant):
        super().__init__()
        assert variant in ('W2','W3','W4') and old.temporal_upgrade and old.causal
        self.keep_intra = variant != 'W3'
        if self.keep_intra:
            self.heads = old.heads
            self.qkv = old.qkv
            self.output_intra = old.output_intra
            self.raw_decay = nn.Parameter(old.raw_decay[:,0,:].detach().clone())
            self.attention_dropout = old.attention_dropout
        self.norm = old.norm
        self.dropout = old.dropout
        self.observe = nn.Sequential(nn.Linear(3*d, WIDTH), nn.LayerNorm(WIDTH), nn.Tanh())
        self.transition = nn.Linear(WIDTH, 2*WIDTH, bias=False)
        self.gain = nn.Linear(2*WIDTH, WIDTH)
        self.write = nn.Linear(WIDTH, 3*d, bias=False)
        self.mix_gate = None
        self.fixed_share = None
        if variant == 'W4':
            with torch.random.fork_rng(devices=[]):
                self.mix_gate = nn.Linear(3*d, 1)
                nn.init.zeros_(self.mix_gate.weight)
                nn.init.zeros_(self.mix_gate.bias)
        self.ignore_events = False
        self.skip_state = False

    def intra(self, x, available, speakers):
        b, length, m, d = x.shape
        q,k,v = self.qkv(x).reshape(b,length,m,3,self.heads,d//self.heads).unbind(3)
        q,k,v = (z.permute(0,2,3,1,4) for z in (q,k,v))
        pos = torch.arange(length, device=x.device)
        gap = pos[:,None] - pos[None,:]
        same = (speakers @ speakers.transpose(1,2)) > .5
        active = available.transpose(1,2)
        mask = (same & (gap >= 0))[:,None] & active[...,None] & active[:,:,None,:]
        logits = (q @ k.transpose(-1,-2))/math.sqrt(d//self.heads)
        decay = F.softplus(self.raw_decay)[None,:,:,None,None]
        weights = masked_softmax(logits-decay*gap.abs(), mask[:,:,None])
        z = (self.attention_dropout(weights) @ v).permute(0,3,1,2,4).reshape_as(x)
        return self.output_intra(z)

    def forward(self, value, available, speakers):
        active = available.unsqueeze(-1)
        valid = speakers.sum(-1) > .5
        x = self.norm(value)*active
        obs = self.observe(x.flatten(2))*valid.unsqueeze(-1)
        state, prior, has = SpeakerFilter.filter(self, obs, speakers, valid)
        self.context = (prior,has)
        update = self.write(state).reshape_as(value)*has[:,:,None,None]
        if self.skip_state:
            update = torch.zeros_like(update)
        if self.keep_intra:
            intra = self.intra(x,available,speakers)
            if self.mix_gate is None or self.skip_state:
                update = update + intra
            else:
                share = self.fixed_share
                if share is None:
                    share = torch.sigmoid(self.mix_gate(torch.cat((x, intra, update), -1)))
                share = torch.where(has[:,:,None,None] & active, share, 0.5)
                if not self.training:
                    self.share = share.detach().squeeze(-1)
                update = (2*share)*update + (2*(1-share))*intra
        return (value + self.dropout(update))*active


class AxisModel(DialogueMMMixer):
    def __init__(self, cfg, variant):
        super().__init__(cfg)
        assert cfg.block_order=='O2' and not self.uses_auxiliary_heads
        with torch.random.fork_rng(devices=[]):
            for block in self.blocks:
                block.temporal = StateAxis(block.temporal, cfg.dim, variant)
            self.forecast = nn.Linear(WIDTH,cfg.classes)

    def forward(self,batch):
        out = super().forward(batch)
        prior,has = self.blocks[-1].temporal.context
        out['prior_logits'] = self.forecast(prior)
        out['has_prior'] = has
        for block in self.blocks:
            block.temporal.context = None
        return out

    def control(self,mode):
        assert mode in ('full','no_events','no_state')
        for block in self.blocks:
            block.temporal.ignore_events = mode=='no_events'
            block.temporal.skip_state = mode=='no_state'
