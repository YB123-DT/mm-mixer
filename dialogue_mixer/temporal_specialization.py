"""Optional modality-specific temporal transforms cloned from the shared L axis."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .model import SpeakerTemporalMixing, masked_softmax


class ModalitySpecificTemporalMixing(SpeakerTemporalMixing):
    """Specialize selected L transforms while retaining relation/head decays.

    Parameter copies consume no random draws. The initial functions equal the
    shared upgraded L function; split GEMM kernels may differ by floating ULPs.
    """

    def __init__(self, config):
        mode = config.temporal_sharing
        if mode not in ('qkv', 'gate', 'output', 'full'):
            raise ValueError('modality-specific L requires qkv, gate, output, or full')
        if not (config.temporal_upgrade and config.temporal_axis and config.speaker_decoupling):
            raise ValueError('modality-specific L requires the upgraded speaker-decoupled temporal axis')
        super().__init__(config)
        selected = {'qkv'} if mode == 'qkv' else {'gate'} if mode == 'gate' else {
            'output_intra', 'output_inter'} if mode == 'output' else {
            'norm', 'qkv', 'gate', 'output_intra', 'output_inter'}
        for name in selected:
            original = getattr(self, name)
            setattr(self, name, nn.ModuleList(copy.deepcopy(original) for _ in range(3)))

    @staticmethod
    def _transform(module, value, batch_size):
        if not isinstance(module, nn.ModuleList):
            return module(value)
        grouped = value.reshape(batch_size, 3, *value.shape[1:])
        return torch.stack([transform(grouped[:, modality])
                            for modality, transform in enumerate(module)], dim=1).flatten(0, 1)

    def forward(self, value, available, speakers):
        batch, length, modalities, width = value.shape
        if isinstance(self.norm, nn.ModuleList):
            x = value.permute(0, 2, 1, 3).reshape(batch * modalities, length, width)
            x = self._transform(self.norm, x, batch)
        else:
            x = self.norm(value).permute(0, 2, 1, 3).reshape(batch * modalities, length, width)
        active = available.permute(0, 2, 1).reshape(batch * modalities, length)
        x = x * active.unsqueeze(-1)
        q, k, v = self._transform(self.qkv, x, batch).reshape(
            batch * modalities, length, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(width // self.heads)
        positions = torch.arange(length, device=value.device)
        distance = (positions[:, None] - positions[None, :]).abs().to(scores.dtype)
        valid_pair = active[:, :, None] & active[:, None, :]
        if self.causal:
            valid_pair = valid_pair & (positions[None, :] <= positions[:, None])
        same = (speakers @ speakers.transpose(1, 2)) > .5
        same = same[:, None].expand(batch, modalities, length, length).reshape(
            batch * modalities, length, length)
        tracks, has_keys = [], []
        for index, relation in enumerate((same, ~same)):
            decay = F.softplus(self.raw_decay[:, index, :])
            decay = decay.unsqueeze(0).expand(batch, -1, -1).reshape(
                batch * modalities, self.heads, 1, 1)
            allowed = valid_pair & relation
            attention = masked_softmax(scores - decay * distance, allowed[:, None])
            mixed = (self.attention_dropout(attention) @ v).transpose(1, 2).reshape(
                batch * modalities, length, width)
            projection = self.output_intra if index == 0 else self.output_inter
            tracks.append(self._transform(projection, mixed, batch))
            has_keys.append(allowed.any(-1, keepdim=True))
        gate = torch.sigmoid(self._transform(self.gate, torch.cat((x, *tracks), dim=-1), batch))
        gate = torch.where(~has_keys[1], torch.ones_like(gate), gate)
        gate = torch.where(~has_keys[0], torch.zeros_like(gate), gate)
        update = gate * tracks[0] + (1 - gate) * tracks[1]
        update = update.reshape(batch, modalities, length, width).permute(0, 2, 1, 3)
        return self._residual(value, update, available)
