# Source: vendor/meld/model.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
import contextvars

# vendor/meld/model.py:28
class ResidualChannel:
    def __init__(self):
        self._slot = contextvars.ContextVar(f"meld_pair_residual_{id(self)}", default=None)

    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        return clone

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__init__()

    def publish(self, value):
        self._slot.set(value)

    def consume(self):
        value = self._slot.get()
        if value is None:
            raise RuntimeError("pairwise residual was not published or was already consumed")
        self._slot.set(None)
        return value


# vendor/meld/model.py:54
class PairwiseCross(nn.Module):
    """Exact HO_WO_TAV parameterization: VA/VT/AT active, TAV slot zeroed."""

    interaction_names = ("va", "vt", "at")

    def __init__(self, dim=256, rank=32):
        super().__init__()
        self.dim, self.rank = int(dim), int(rank)
        self.pair_projections = nn.ModuleList(nn.Linear(dim, rank) for _ in range(3))
        # Kept to match the IEMOCAP HO_WO_TAV module parameterization exactly.
        self.triple_projections = nn.ModuleList(nn.Linear(dim, rank) for _ in range(3))
        self.output = nn.Linear(4 * rank, dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, tokens):
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (3, self.dim):
            raise ValueError(f"expected [batch, 3, {self.dim}] modality tokens")
        projected = [layer(tokens[:, i]) for i, layer in enumerate(self.pair_projections)]
        va, vt, at = projected[0] * projected[1], projected[0] * projected[2], projected[1] * projected[2]
        tav_disabled = torch.zeros_like(va)
        return self.output(torch.cat((va, vt, at, tav_disabled), dim=-1))


# vendor/meld/model.py:102
class MixerBlock(nn.Module):
    def __init__(self, k=6, dim=256, hidden=1536, reverse=False):
        super().__init__()
        self.reverse = bool(reverse)
        self.norm_sub = nn.LayerNorm(dim)
        self.subspace_mlp = nn.Sequential(nn.Linear(k, 2 * k), nn.GELU(), nn.Linear(2 * k, k))
        self.norm_modal = nn.LayerNorm(dim)
        self.route = nn.Linear(3, 3, bias=False)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.use_sub = True
        self.use_mod = True
        self.use_ffn = True

    def _subspace(self, value):
        mixed = self.subspace_mlp(self.norm_sub(value).transpose(-1, -2)).transpose(-1, -2)
        return value + mixed

    def _modality(self, value):
        mixed = self.norm_modal(value).permute(0, 2, 3, 1)
        mixed = self.route(mixed).permute(0, 3, 1, 2)
        return value + mixed

    def forward(self, value):
        if self.reverse:
            if self.use_mod:
                value = self._modality(value)
            if self.use_sub:
                value = self._subspace(value)
        else:
            if self.use_sub:
                value = self._subspace(value)
            if self.use_mod:
                value = self._modality(value)
        return value + self.ffn(self.norm_ffn(value)) if self.use_ffn else value


# vendor/meld/model.py:139
class FactorizedMixerEncoder(nn.Module):
    def __init__(self, channel, dropout=0.2, layers=2, hidden=1536, rank=32):
        super().__init__()
        del dropout  # M4's validated Mixer block contains no internal dropout.
        self.token_count, self.token_dim = 6, 256
        self.split = nn.Linear(256, self.token_count * self.token_dim)
        self.blocks = nn.ModuleList(
            MixerBlock(self.token_count, self.token_dim, hidden, reverse=index % 2 == 1)
            for index in range(layers)
        )
        self.output_projection = nn.Identity()
        self.cross = PairwiseCross(256, rank)
        object.__setattr__(self, "_channel", channel)

    def forward(self, inputs):
        batch, modalities, _ = inputs.shape
        value = self.split(inputs).reshape(batch, modalities, self.token_count, self.token_dim)
        for block in self.blocks:
            value = block(value)
        grouped = self.output_projection(value.mean(dim=2))
        self._channel.publish(self.cross(grouped))
        return grouped


# vendor/meld/model.py:163
class FactorizedMixerOnlyEncoder(nn.Module):
    def __init__(self, dropout=0.2, layers=2, hidden=1536):
        super().__init__()
        del dropout
        self.token_count, self.token_dim = 6, 256
        self.split = nn.Linear(256, self.token_count * self.token_dim)
        self.blocks = nn.ModuleList(
            MixerBlock(self.token_count, self.token_dim, hidden, reverse=index % 2 == 1)
            for index in range(layers)
        )
        self.output_projection = nn.Identity()

    def forward(self, inputs):
        batch, modalities, _ = inputs.shape
        value = self.split(inputs).reshape(
            batch, modalities, self.token_count, self.token_dim
        )
        for block in self.blocks:
            value = block(value)
        return self.output_projection(value.mean(dim=2))


# vendor/meld/model.py:185
class ResidualIntegrator(nn.Module):
    def __init__(self, integrator, channel, scale=1.0):
        super().__init__()
        self.base_integrator = integrator
        self.scale = float(scale)
        object.__setattr__(self, "_channel", channel)

    def forward(self, pooled):
        return self.base_integrator(pooled) + self.scale * self._channel.consume()


# vendor/meld/model.py:303
def _install_pairwise(model, mixer):
    channel = ResidualChannel()
    if mixer:
        model.transformer_encoder = FactorizedMixerEncoder(channel, dropout=0.2, layers=2, hidden=1536, rank=32)
        model.experiment_lr_multiplier = 2.0
        model.capacity_variant = "M4_K6_D256_L2_H1536_PAIR_WO_TAV"
    else:
        model.transformer_encoder = EncoderPublisher(model.transformer_encoder, channel, rank=32)
        model.experiment_lr_multiplier = 1.0
        model.capacity_variant = "S15M_PAIR_WO_TAV"
    model.feature_integrator = ResidualIntegrator(model.feature_integrator, channel, scale=1.0)
    return model


# vendor/meld/model.py:317
def _install_mixer_only(model):
    model.transformer_encoder = FactorizedMixerOnlyEncoder(
        dropout=0.2, layers=2, hidden=1536
    )
    model.experiment_lr_multiplier = 2.0
    model.capacity_variant = "M4_K6_D256_L2_H1536_NO_PAIR"
    return model

