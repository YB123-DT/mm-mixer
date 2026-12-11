"""A separately carried fourth state, with preserved original T/A/V kernels.

Relay modes append S without changing initial logits. ``private_l`` additionally
blocks direct TAV cross-edges and every S->TAV edge; it is a different hypothesis
and intentionally is not initialization-equivalent to the original model.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math

import torch
from torch import nn
import torch.nn.functional as F

from .model import DialogueMMMixer, MODALITIES, SpeakerTemporalMixing, masked_softmax


class _IsolatedSynergyRNG(nn.Module):
    """S masks vary, while the original TAV default RNG stream is unchanged.

    Fork the active device and CPU generators, draw a seed inside that fork,
    mix in a checkpointed call counter and a branch salt, then seed only those
    generators. Restore default states afterwards. Evaluation does not fork,
    draw, or advance the counter. Counters are buffers, not learned parameters.
    """

    def __init__(self, salt):
        super().__init__()
        self.register_buffer("synergy_rng_counter", torch.zeros((), dtype=torch.long))
        self._synergy_salt = salt

    @contextmanager
    def isolated_synergy_rng(self, reference):
        if not self.training:
            yield
            return
        self.synergy_rng_counter.add_(1)
        counter = int(self.synergy_rng_counter.item())
        device_index = reference.device.index
        if reference.is_cuda and device_index is None:
            device_index = torch.cuda.current_device()
        devices = [device_index] if reference.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            draw = int(torch.randint(0, 2**31 - 1, (), device=reference.device).item())
            seed = (draw ^ (counter * 0x9E3779B1) ^ self._synergy_salt) % (2**63 - 1)
            torch.random.default_generator.manual_seed(seed)
            if reference.is_cuda:
                torch.cuda.default_generators[device_index].manual_seed(seed)
            yield


class SynergyTemporalMixing(_IsolatedSynergyRNG):
    def __init__(self, original, *, temporal_synergy, salt):
        super().__init__(salt)
        self.temporal_synergy = temporal_synergy
        # Adopt existing objects rather than initialize another backbone.
        for name in ("heads", "causal", "speaker_decoupling", "temporal_upgrade", "temporal_modalities"):
            setattr(self, name, getattr(original, name))
        for name in ("norm", "qkv", "output_intra", "output_inter", "gate", "attention_dropout", "dropout"):
            setattr(self, name, getattr(original, name))
        self.raw_decay = original.raw_decay
        if temporal_synergy:
            self.s_raw_decay = nn.Parameter(original.raw_decay[0].detach().clone())

    def _residual(self, value, update, available):
        return SpeakerTemporalMixing._residual(self, value, update, available)

    def synergy_forward(self, value, available, speakers):
        if not self.temporal_synergy:
            return value * available.unsqueeze(-1)
        b, length, d = value.shape
        x = self.norm(value) * available.unsqueeze(-1)
        q, k, v = self.qkv(x).reshape(b, length, 3, self.heads, d // self.heads).unbind(2)
        q, k, v = (part.transpose(1, 2) for part in (q, k, v))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        positions = torch.arange(length, device=value.device)
        distance = (positions[:, None] - positions[None, :]).abs().to(scores.dtype)
        valid = available[:, :, None] & available[:, None, :]
        valid = valid & (positions[None, :] <= positions[:, None])
        same = (speakers @ speakers.transpose(1, 2)) > .5
        tracks, present = [], []
        for relation, rel_mask in enumerate((same, ~same)):
            allowed = valid & rel_mask
            decay = F.softplus(self.s_raw_decay[relation]).view(1, self.heads, 1, 1)
            attention = masked_softmax(scores - decay * distance, allowed[:, None])
            mixed = (self.attention_dropout(attention) @ v).transpose(1, 2).reshape(b, length, d)
            projection = self.output_intra if relation == 0 else self.output_inter
            tracks.append(projection(mixed))
            present.append(allowed.any(-1, keepdim=True))
        gate = torch.sigmoid(self.gate(torch.cat((x, *tracks), dim=-1)))
        gate = torch.where(~present[1], torch.ones_like(gate), gate)
        gate = torch.where(~present[0], torch.zeros_like(gate), gate)
        update = gate * tracks[0] + (1 - gate) * tracks[1]
        return (value + self.dropout(update)) * available.unsqueeze(-1)

    def forward(self, value, available, speakers):
        tav = SpeakerTemporalMixing.forward(
            self, value[:, :, :3].contiguous(), available[:, :, :3].contiguous(), speakers)
        with self.isolated_synergy_rng(value):
            synergy = self.synergy_forward(value[:, :, 3], available[:, :, 3], speakers)
        return torch.cat((tav, synergy.unsqueeze(2)), dim=2)


class SynergyModalityMixing(_IsolatedSynergyRNG):
    def __init__(self, original, *, private, salt):
        super().__init__(salt)
        self.norm, self.mixer, self.value, self.dropout = original.norm, original.mixer, original.value, original.dropout
        self.private = private
        self.s_to_tav = nn.Parameter(torch.zeros(3))
        self.tav_to_s = nn.Parameter(torch.full((3,), 1 / 3))
        self.s_self = nn.Parameter(torch.zeros(()))

    def forward(self, value, available, uncertainty=None):
        tav, synergy = value[:, :, :3].contiguous(), value[:, :, 3]
        tav_available, s_available = available[:, :, :3].contiguous(), available[:, :, 3]
        x = self.norm(tav) * tav_available.unsqueeze(-1)
        sx = self.norm(synergy) * s_available.unsqueeze(-1)
        allowed = tav_available.unsqueeze(-1) & tav_available.unsqueeze(-2)
        route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed
        if self.private:
            route = route * torch.eye(3, device=value.device, dtype=value.dtype)
        transformed = self.value(x)
        s_transformed = self.value(sx)
        col = self.s_to_tav.expand(*value.shape[:2], 3) * tav_available * s_available.unsqueeze(-1)
        if self.private:
            col = col * 0
        row = self.tav_to_s.expand(*value.shape[:2], 3) * tav_available * s_available.unsqueeze(-1)
        diagonal = self.s_self.expand(*value.shape[:2]) * s_available
        update_tav = route @ transformed + col.unsqueeze(-1) * s_transformed.unsqueeze(-2)
        tav = (tav + self.dropout(update_tav)) * tav_available.unsqueeze(-1)
        s_update = (row.unsqueeze(-2) @ transformed).squeeze(-2) + diagonal.unsqueeze(-1) * s_transformed
        with self.isolated_synergy_rng(value):
            synergy = (synergy + self.dropout(s_update)) * s_available.unsqueeze(-1)
        top = torch.cat((route, col.unsqueeze(-1)), dim=-1)
        bottom = torch.cat((row, diagonal.unsqueeze(-1)), dim=-1).unsqueeze(-2)
        return torch.cat((tav, synergy.unsqueeze(2)), dim=2), torch.cat((top, bottom), dim=-2)


class SynergyBlock(_IsolatedSynergyRNG):
    def __init__(self, original, *, mode, index):
        super().__init__(0xF3A0 + index)
        self.reverse = original.reverse
        self.temporal = SynergyTemporalMixing(original.temporal, temporal_synergy=mode != "relay_no_l", salt=0xA170 + index)
        self.modality = SynergyModalityMixing(original.modality, private=mode == "private_l", salt=0xB170 + index)
        self.norm, self.ffn = original.norm, original.ffn

    def forward(self, value, available, speakers, uncertainty=None):
        if self.reverse:
            value, route = self.modality(value, available, uncertainty)
            value = self.temporal(value, available, speakers)
        else:
            value = self.temporal(value, available, speakers)
            value, route = self.modality(value, available, uncertainty)
        tav = value[:, :, :3].contiguous()
        tav = (tav + self.ffn(self.norm(tav))) * available[:, :, :3, None]
        with self.isolated_synergy_rng(value):
            synergy = value[:, :, 3]
            synergy = (synergy + self.ffn(self.norm(synergy))) * available[:, :, 3, None]
        return torch.cat((tav, synergy.unsqueeze(2)), dim=2), route


class SynergyClassifier(nn.Linear):
    """Expose a 4D Linear parameter but retain the original 3D GEMM shape."""

    def __init__(self, original, dim):
        nn.Module.__init__(self)
        self.in_features = original.in_features + dim
        self.out_features = original.out_features
        self.original_width = original.in_features
        self.weight = nn.Parameter(F.pad(original.weight.detach(), (0, dim)))
        self.bias = original.bias

    def forward(self, value):
        tav = F.linear(value[..., :self.original_width].contiguous(),
                       self.weight[:, :self.original_width].contiguous(), self.bias)
        synergy = F.linear(value[..., self.original_width:], self.weight[:, self.original_width:])
        return tav + synergy


class SynergyDialogueMMMixer(DialogueMMMixer):
    def __init__(self, config):
        if config.synergy_mode not in ("relay_no_l", "relay_l", "private_l"):
            raise ValueError("expected an explicit synergy mode")
        super().__init__(replace(config, synergy_mode="none"))
        self.config = config
        self.blocks = nn.ModuleList(SynergyBlock(block, mode=config.synergy_mode, index=i)
                                    for i, block in enumerate(self.blocks))
        self.classifier = SynergyClassifier(self.classifier, config.dim)

    def forward(self, batch, *, dropped_available_override=None):
        # Same raw validation/projection policy as the original three-modality
        # model. Virtual S is introduced only after physical/dropout masks exist.
        valid, speakers = batch["umask"].bool(), batch["qmask"]
        if valid.ndim != 2 or speakers.shape != (*valid.shape, self.config.speakers):
            raise ValueError("expected umask[B,L] and qmask[B,L,N_spk]")
        onehot = ((speakers == 0) | (speakers == 1)).all(-1) & (speakers.sum(-1) == 1)
        if not torch.isfinite(speakers).all() or not onehot[valid].all():
            raise ValueError("each valid utterance must have one finite one-hot speaker")
        provided = batch.get("physical_available")
        if provided is not None:
            if (not torch.is_tensor(provided) or provided.shape != (*valid.shape, 3)
                    or provided.device != valid.device or provided.is_complex()
                    or not ((provided == 0) | (provided == 1)).all()):
                raise ValueError("physical_available must be binary[B,L,3]")
            provided = provided.bool()
            if provided[~valid].any():
                raise ValueError("physical_available must be false at padding")
        raw, presence = [], []
        for modality in MODALITIES:
            x = batch[modality]
            if x.shape != (*valid.shape, self.config.input_dims[modality]) or not torch.isfinite(x[valid]).all():
                raise ValueError("invalid or nonfinite modality features")
            x = torch.where(valid.unsqueeze(-1), x, torch.zeros_like(x))
            raw.append(x)
            presence.append((torch.linalg.vector_norm(x.float(), dim=-1) > self.config.missing_threshold) & valid)
        physical = torch.stack(presence, -1) if provided is None else provided
        if dropped_available_override is None:
            dropped = self._drop_modalities(physical)
        else:
            dropped = dropped_available_override
            if (not torch.is_tensor(dropped) or dropped.dtype != torch.bool or dropped.shape != physical.shape
                    or dropped.device != physical.device or (dropped & ~physical).any()
                    or (physical.any(-1) & ~dropped.any(-1)).any()):
                raise ValueError("invalid retained physical-modality override")
        projected = [self.projections[m](self.input_feature_dropout(x)) * physical[..., i, None]
                     for i, (m, x) in enumerate(zip(MODALITIES, raw))]
        tav = torch.stack(projected, dim=2) * dropped.unsqueeze(-1)
        synergy = tav.new_zeros(*valid.shape, 1, self.config.dim)
        hidden = torch.cat((tav, synergy), 2)
        available = torch.cat((dropped, dropped.any(-1, keepdim=True)), -1)
        speakers = speakers.to(hidden.dtype)
        routes = []
        for block in self.blocks:
            hidden, route = block(hidden, available, speakers)
            routes.append(route)
        fused = (hidden * available.unsqueeze(-1)).flatten(-2)
        logits = self.classifier(fused) * valid.unsqueeze(-1)
        return dict(logits=logits, aux_logits=None, uncertainty=None, available=available,
                    dropped_available=dropped, physical_available=physical, umask=valid,
                    auxiliary_available=physical, auxiliary_hidden=None, routing_uncertainty=None,
                    hidden=hidden, fused=fused, weights=None, routes=torch.stack(routes))
