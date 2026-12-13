"""Causal speaker filter added to the archived O2, without changing the base model."""
import torch
from torch import nn
from torch.nn import functional as F
from dialogue_mixer.model import DialogueMMMixer
from dialogue_mixer.loss import dialogue_loss

WIDTH = 64
PRIOR_WEIGHT = 0.1


def previous_indices(qmask, valid):
    b, length = valid.shape
    pos = torch.arange(length, device=valid.device)
    same = (qmask.float() @ qmask.float().transpose(1, 2)) > .5
    allowed = same & valid[:, None, :] & (pos[None, :] < pos[:, None])
    return torch.where(allowed, pos, -1).amax(-1)


def take(x, index):
    return x.gather(1, index.clamp_min(0).unsqueeze(-1).expand(-1, -1, x.size(-1)))


def recurrence(a, b, previous):
    # Compose the affine updates x[t] = a[t]*x[p(t)] + b[t] by pointer doubling.
    index = previous
    for _ in range((previous.size(1)-1).bit_length()):
        exists = (index >= 0).unsqueeze(-1)
        b = torch.where(exists, b + a * take(b, index), b)
        a = torch.where(exists, a * take(a, index), a)
        index = torch.where(index >= 0, index.gather(1, index.clamp_min(0)), index)
    return b


class SpeakerFilter(DialogueMMMixer):
    def __init__(self, config):
        super().__init__(config)
        assert config.block_order == 'O2' and config.causal and not self.uses_auxiliary_heads
        self.ignore_events = False
        with torch.random.fork_rng(devices=[]):
            self.observe = nn.Sequential(nn.Linear(3*config.dim, WIDTH), nn.LayerNorm(WIDTH), nn.Tanh())
            self.transition = nn.Linear(WIDTH, 2*WIDTH, bias=False)
            self.gain = nn.Linear(2*WIDTH, WIDTH)
            self.forecast = nn.Linear(WIDTH, config.classes)
            self.correction = nn.Linear(WIDTH, config.classes, bias=False)
            nn.init.zeros_(self.correction.weight)

    def filter(self, x, speakers, valid):
        p = previous_indices(speakers, valid)
        has = (p >= 0) & valid
        # Exclusive prefix difference sums only utterances strictly between turns.
        prefix = F.pad(x.cumsum(1), (0,0,1,0))
        gap = torch.arange(x.size(1), device=x.device) - p - 1
        active = has & (gap > 0)
        events = (prefix[:, :-1] - take(prefix, p+1)) / gap.clamp_min(1).unsqueeze(-1)
        events = events * active.unsqueeze(-1)
        if self.ignore_events:
            events = torch.zeros_like(events)
        rate, target = self.transition(events).chunk(2, -1)
        rate = torch.sigmoid(rate) * (active & (not self.ignore_events)).unsqueeze(-1)
        drift = rate * target.tanh()
        gain = torch.sigmoid(self.gain(torch.cat((x, events), -1)))
        gain = torch.where(has.unsqueeze(-1), gain, torch.ones_like(gain))
        state = recurrence((1-gain)*(1-rate), (1-gain)*drift + gain*x, p)
        prior = ((1-rate)*take(state, p) + drift) * has.unsqueeze(-1)
        return state, prior, has

    def forward(self, batch):
        # Capture the M1 output before L1. Never use contextualized O2 features as observations.
        first = []
        handle = self.blocks[0].temporal.register_forward_pre_hook(lambda m, args: first.append(args[0]))
        try:
            out = super().forward(batch)
        finally:
            handle.remove()
        valid = out['umask'].bool()
        x = self.observe(first[0].flatten(2)) * valid.unsqueeze(-1)
        state, prior, has = self.filter(x, batch['qmask'], valid)
        out['prior_logits'] = self.forecast(prior)
        out['has_prior'] = has
        out['logits'] = out['logits'] + self.correction(state) * has.unsqueeze(-1)
        return out


def state_loss(out, labels, *args, **kwargs):
    losses = dialogue_loss(out, labels, *args, **kwargs)
    mask = out['has_prior']
    if mask.any():
        losses['loss'] = losses['loss'] + PRIOR_WEIGHT * F.cross_entropy(
            out['prior_logits'][mask], labels[mask])
    return losses
