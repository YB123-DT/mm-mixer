"""Isolated causal L-axis hypotheses; the original temporal path stays available.

N1 adds a signed, zero-initialized speaker-baseline difference before the
existing residual dropout. N5 changes both attention tracks to strict history;
its Inter keys/values describe the other speaker's available modalities jointly.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .model import SpeakerTemporalMixing, masked_softmax


class SpeakerBaselineDeviation(SpeakerTemporalMixing):
    """N1: original attention plus a same-speaker strict-history difference.

    The baseline is the arithmetic mean of available pre-LN-normalized vectors
    for that speaker and modality. An utterance without such history contributes
    no difference. Each block learns three signed scalar coefficients.
    """

    def __init__(self, config):
        super().__init__(config)
        self.delta_gate = nn.Parameter(torch.zeros(3))

    def difference(self, value, available, speakers):
        b, length, modalities, d = value.shape
        x = self.norm(value) * available.unsqueeze(-1)
        positions = torch.arange(length, device=value.device)
        same = (speakers @ speakers.transpose(1, 2)) > .5
        previous = positions[None, :] < positions[:, None]
        allowed = (same[:, None] & previous & available.permute(0, 2, 1)[:, :, None, :]
                   & available.permute(0, 2, 1)[:, :, :, None])
        count = allowed.sum(-1, keepdim=True)
        weights = allowed.to(x.dtype) / count.clamp_min(1)
        history = weights @ x.permute(0, 2, 1, 3)
        delta = (x.permute(0, 2, 1, 3) - history) * (count > 0)
        return delta.permute(0, 2, 1, 3)

    def forward(self, value, available, speakers):
        # This is the original attention computation, including its RNG draw
        # order. Only the final pre-dropout update receives the N1 difference.
        b, length, modalities, d = value.shape
        x = self.norm(value).permute(0, 2, 1, 3).reshape(b * modalities, length, d)
        active = available.permute(0, 2, 1).reshape(b * modalities, length)
        x = x * active.unsqueeze(-1)
        q, k, v = self.qkv(x).reshape(b * modalities, length, 3, self.heads, d // self.heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        positions = torch.arange(length, device=value.device)
        distance = (positions[:, None] - positions[None, :]).abs().to(scores.dtype)
        valid_pair = active[:, :, None] & active[:, None, :]
        if self.causal:
            valid_pair = valid_pair & (positions[None, :] <= positions[:, None])
        if not self.speaker_decoupling:
            attention = masked_softmax(scores - F.softplus(self.raw_decay[0]) * distance, valid_pair[:, None])
            mixed = (self.attention_dropout(attention) @ v).transpose(1, 2).reshape(b * modalities, length, d)
            update = self.output(mixed).reshape(b, modalities, length, d).permute(0, 2, 1, 3)
        else:
            same = (speakers @ speakers.transpose(1, 2)) > .5
            same = same[:, None].expand(b, modalities, length, length).reshape(b * modalities, length, length)
            tracks, has_keys = [], []
            for index, relation in enumerate((same, ~same)):
                if self.temporal_upgrade:
                    decay = F.softplus(self.raw_decay[:, index, :])
                    decay = decay.unsqueeze(0).expand(b, -1, -1).reshape(b * modalities, self.heads, 1, 1)
                    projection = self.output_intra if index == 0 else self.output_inter
                else:
                    decay = F.softplus(self.raw_decay)[index]
                    projection = self.output
                allowed = valid_pair & relation
                attention = masked_softmax(scores - decay * distance, allowed[:, None])
                mixed = (self.attention_dropout(attention) @ v).transpose(1, 2).reshape(b * modalities, length, d)
                tracks.append(projection(mixed))
                has_keys.append(allowed.any(-1, keepdim=True))
            gate = torch.sigmoid(self.gate(torch.cat((x, *tracks), dim=-1)))
            gate = torch.where(~has_keys[1], torch.ones_like(gate), gate)
            gate = torch.where(~has_keys[0], torch.zeros_like(gate), gate)
            update = gate * tracks[0] + (1 - gate) * tracks[1]
            update = update.reshape(b, modalities, length, d).permute(0, 2, 1, 3)
        update = update + self.difference(value, available, speakers) * self.delta_gate.view(1, 1, 3, 1)
        return self._residual(value, update, available)


class JointInterTemporalMixing(SpeakerTemporalMixing):
    """N5-B/C: modality-specific Intra, jointly represented Inter history.

    Both tracks exclude the current utterance. N5-B uses three modality queries.
    N5-C computes one joint-query Inter attention, with the mean positive
    modality-specific Inter decay per head, and broadcasts its context. The
    fusion projection is shared by sources and the optional joint query.
    """

    def __init__(self, config):
        if not (config.causal and config.speaker_decoupling and config.temporal_upgrade):
            raise ValueError("joint Inter requires causal upgraded speaker-decoupled attention")
        super().__init__(config)
        self.joint_query = config.temporal_mechanism == "joint_query_inter"
        # Preserve all original seeded weights and later initialization draws.
        with torch.random.fork_rng(devices=[]):
            self.joint_fusion = nn.Linear(3 * config.dim + 3, config.dim, bias=False)

    def joint_representation(self, normalized, available):
        masked = normalized * available.unsqueeze(-1)
        joint = self.joint_fusion(torch.cat((masked.flatten(-2), available.to(masked.dtype)), -1))
        return joint * available.any(-1, keepdim=True)

    def forward(self, value, available, speakers):
        b, length, modalities, d = value.shape
        normalized = self.norm(value) * available.unsqueeze(-1)
        x = normalized.permute(0, 2, 1, 3).reshape(b * modalities, length, d)
        active = available.permute(0, 2, 1).reshape(b * modalities, length)
        q, k, v = self.qkv(x).reshape(b * modalities, length, 3, self.heads, d // self.heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        positions = torch.arange(length, device=value.device)
        previous = positions[None, :] < positions[:, None]
        distance = (positions[:, None] - positions[None, :]).abs().to(q.dtype)
        same = (speakers @ speakers.transpose(1, 2)) > .5
        same_flat = same[:, None].expand(b, modalities, length, length).reshape(b * modalities, length, length)
        intra_allowed = active[:, :, None] & active[:, None, :] & same_flat & previous
        intra_decay = F.softplus(self.raw_decay[:, 0, :]).unsqueeze(0).expand(b, -1, -1)
        intra_decay = intra_decay.reshape(b * modalities, self.heads, 1, 1)
        intra_attention = masked_softmax((q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
                                         - intra_decay * distance, intra_allowed[:, None])
        intra = (self.attention_dropout(intra_attention) @ v).transpose(1, 2).reshape(b * modalities, length, d)
        intra = self.output_intra(intra)

        joint = self.joint_representation(normalized, available)
        joint_active = available.any(-1)
        # Q/K/V reuse exactly the original shared linear maps; there is no
        # second independently learned key/value coordinate system.
        if self.joint_query:
            joint_qkv = F.linear(joint, self.qkv.weight).reshape(b, length, 3, self.heads, d // self.heads)
            joint_q, joint_k, joint_v = (t.transpose(1, 2) for t in joint_qkv.unbind(2))
        else:
            joint_kv = F.linear(joint, self.qkv.weight[d:]).reshape(b, length, 2, self.heads, d // self.heads)
            joint_k, joint_v = (t.transpose(1, 2) for t in joint_kv.unbind(2))
        inter_relation = (~same) & previous
        if self.joint_query:
            inter_allowed_joint = joint_active[:, :, None] & joint_active[:, None, :] & inter_relation
            decay = F.softplus(self.raw_decay[:, 1, :]).mean(0).view(1, self.heads, 1, 1)
            attention = masked_softmax((joint_q @ joint_k.transpose(-1, -2)) / math.sqrt(d // self.heads)
                                       - decay * distance, inter_allowed_joint[:, None])
            mixed = (self.attention_dropout(attention) @ joint_v).transpose(1, 2).reshape(b, length, d)
            mixed = self.output_inter(mixed)
            inter = mixed[:, None].expand(b, modalities, length, d).reshape(b * modalities, length, d)
            inter_allowed = (inter_allowed_joint[:, None].expand(b, modalities, length, length)
                             & available.permute(0, 2, 1)[:, :, :, None]).reshape(b * modalities, length, length)
        else:
            joint_k = joint_k[:, None].expand(b, modalities, self.heads, length, d // self.heads)
            joint_v = joint_v[:, None].expand_as(joint_k)
            joint_k = joint_k.reshape(b * modalities, self.heads, length, d // self.heads)
            joint_v = joint_v.reshape_as(joint_k)
            inter_allowed = active[:, :, None] & joint_active[:, None, None, :].expand(b, modalities, length, length).reshape(b * modalities, length, length)
            inter_allowed = inter_allowed & inter_relation[:, None].expand(b, modalities, length, length).reshape(b * modalities, length, length)
            decay = F.softplus(self.raw_decay[:, 1, :]).unsqueeze(0).expand(b, -1, -1).reshape(b * modalities, self.heads, 1, 1)
            attention = masked_softmax((q @ joint_k.transpose(-1, -2)) / math.sqrt(d // self.heads)
                                       - decay * distance, inter_allowed[:, None])
            inter = (self.attention_dropout(attention) @ joint_v).transpose(1, 2).reshape(b * modalities, length, d)
            inter = self.output_inter(inter)
        has_intra = intra_allowed.any(-1, keepdim=True)
        has_inter = inter_allowed.any(-1, keepdim=True)
        gate = torch.sigmoid(self.gate(torch.cat((x, intra, inter), -1)))
        gate = torch.where(~has_inter, torch.ones_like(gate), gate)
        gate = torch.where(~has_intra, torch.zeros_like(gate), gate)
        update = gate * intra + (1 - gate) * inter
        update = update.reshape(b, modalities, length, d).permute(0, 2, 1, 3)
        return self._residual(value, update, available)
