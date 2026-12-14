"""Standalone O2 forward path. Inputs are batch-first CSS dialogue features."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ModalityMixing(nn.Module):
    def __init__(self, p, dim=256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mixer = nn.Linear(3, 3, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(p)

    def forward(self, h, mask):
        valid = mask.unsqueeze(-1)
        weights = self.mixer.weight * (valid & mask.unsqueeze(-2))
        update = weights @ self.value(self.norm(h) * valid)
        return (h + self.dropout(update)) * valid


class DialogueMixing(nn.Module):
    direction = "past"

    def __init__(self, p, dim=256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim, bias=False)
        self.output_intra = nn.Linear(dim, dim, bias=False)
        self.output_inter = nn.Linear(dim, dim, bias=False)
        self.output_inter.load_state_dict(self.output_intra.state_dict())
        scales = torch.logspace(math.log10(.005), math.log10(.5), 8)
        self.raw_decay = nn.Parameter(torch.expm1(scales).log().expand(3, 2, 8).clone())
        self.gate = nn.Linear(3*dim, 1)
        self.attention_dropout = nn.Dropout(.1)
        self.dropout = nn.Dropout(p)

    def forward(self, h, mask, speakers):
        b, length, m, d = h.shape
        active = mask.transpose(1, 2).reshape(b*m, length)
        x = self.norm(h).transpose(1, 2).reshape(b*m, length, d) * active[..., None]
        q, k, v = self.qkv(x).reshape(b*m, length, 3, 8, d//8).unbind(2)
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / math.sqrt(d//8)
        pos = torch.arange(length, device=h.device)
        lag = pos[:, None] - pos[None, :]
        valid = active[:, :, None] & active[:, None, :]
        if self.direction != 'both':
            valid = valid & ((lag >= 0) if self.direction == 'past' else (lag <= 0))
        same = (speakers @ speakers.transpose(1, 2) > .5).repeat_interleave(m, dim=0)

        def attend(relation, index, projection):
            decay = F.softplus(self.raw_decay[:, index]).repeat(b, 1)[:, :, None, None]
            allowed = (valid & relation)[:, None]
            z = scores - decay * lag.abs().to(scores.dtype)
            a = z.masked_fill(~allowed, torch.finfo(z.dtype).min).softmax(-1) * allowed
            a = a / a.sum(-1, keepdim=True).clamp_min(torch.finfo(a.dtype).eps)
            out = self.attention_dropout(a) @ v.transpose(1, 2)
            return projection(out.transpose(1, 2).reshape(b*m, length, d))

        intra = attend(same, 0, self.output_intra)
        inter = attend(~same, 1, self.output_inter)
        gate = self.gate(torch.cat((x, intra, inter), -1)).sigmoid()
        gate = torch.where((valid & ~same).any(-1, keepdim=True), gate, 1.)
        update = gate * intra + (1 - gate) * inter
        return (h + self.dropout(update.reshape(b, m, length, d).transpose(1, 2))) * mask[..., None]


class Block(nn.Module):
    def __init__(self, p, dim=256):
        super().__init__()
        self.temporal = DialogueMixing(p, dim)
        self.modality = ModalityMixing(p, dim)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(4*dim, dim), nn.Dropout(p))

    def forward(self, h, mask, speakers):
        h = self.modality(h, mask)
        h = self.temporal(h, mask, speakers)
        return (h + self.ffn(self.norm(h))) * mask[..., None]


class O2(nn.Module):
    def __init__(self, dataset, dim=256):
        super().__init__()
        audio, classes, p, self.mod_drop = {
            'iemocap': (1582, 6, .5, .1), 'meld': (300, 7, .4, 0.),
            'm3ed': (1024, 7, .4, 0.),
            'm3ed_is10': (1582, 7, .4, 0.),
        }[dataset]
        self.projections = nn.ModuleDict({
            key: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim), nn.GELU(), nn.Dropout(p))
            for key, width in zip('tav', (768 if dataset.startswith('m3ed') else 1024, audio, 342))
        })
        self.blocks = nn.ModuleList([Block(p, dim), Block(p, dim)])
        self.classifier = nn.Linear(3*dim, classes)

    def project(self, batch):
        valid = batch['umask'].bool()
        raw = [batch[k].masked_fill(~valid[..., None], 0.) for k in 'tav']
        mask = batch.get('physical_available')
        if mask is None:
            mask = torch.stack([x.float().norm(dim=-1) > 1e-6 for x in raw], -1)
        mask = mask.bool() & valid[..., None]
        if self.training and self.mod_drop:
            drop = (torch.rand(valid.shape, device=mask.device) < self.mod_drop) & (mask.sum(-1) > 1)
            choice = torch.rand(mask.shape, device=mask.device).masked_fill(~mask, -1).argmax(-1)
            mask = mask & ~(F.one_hot(choice, 3).bool() & drop[..., None])
        h = torch.stack([self.projections[k](x) for k, x in zip('tav', raw)], 2) * mask[..., None]
        return h, mask, valid

    def forward(self, batch):
        h, mask, valid = self.project(batch)
        for block in self.blocks:
            h = block(h, mask, batch['qmask'].to(h.dtype))
        return self.classifier(h.flatten(2)) * valid[..., None]


def pure_kd(student_logits, teacher_probs, valid):
    """T=1, lambda=1. Frozen teacher probabilities have shape [3,B,L,C]."""
    target = teacher_probs.detach().mean(0)[valid.bool()]
    return F.kl_div(student_logits[valid.bool()].log_softmax(-1), target, reduction='batchmean')
