from __future__ import annotations

import math
import copy
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


MODALITIES = ("t", "a", "v")


def masked_softmax(scores, allowed, dim=-1):
    """An empty attention row is zero, including in backward and mixed precision."""
    allowed = allowed.expand_as(scores)
    weights = torch.softmax(scores.masked_fill(~allowed, torch.finfo(scores.dtype).min), dim=dim)
    weights = weights * allowed.to(scores.dtype)
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(torch.finfo(scores.dtype).eps)


def normalized_entropy(logits):
    log_p = F.log_softmax(logits.float(), dim=-1)
    return (-(log_p.exp() * log_p).sum(-1) / math.log(logits.size(-1))).clamp(0, 1).detach()


@dataclass(frozen=True)
class MixerConfig:
    dataset: str
    dim: int = 256
    layers: int = 2
    heads: int = 8
    ffn_ratio: int = 4
    dropout: float = 0.4
    attention_dropout: float = 0.1
    modality_dropout: float = 0.1
    causal: bool = True
    missing_threshold: float = 1e-6
    separate_auxiliary_mask: bool = True
    auxiliary_context: str = "first_l"
    temporal_axis: bool = True
    speaker_decoupling: bool = True
    dynamic_modality: bool = True
    auxiliary_entropy: bool = True
    temporal_modalities: str = "tav"
    auxiliary_supervision: bool | None = None
    router_entropy: str | None = None
    fusion_entropy: str | None = None
    temporal_upgrade: bool = False
    route_groups: int = 1
    modality_embedding: str = "none"
    modality_mixing: str | None = None
    fusion_mode: str = "weighted_sum"
    classifier_head: str = "linear"
    static_groups: int = 1
    temporal_sharing: str = "shared"
    ffn_sharing: str = "shared"
    temporal_mechanism: str = "none"
    speaker_transition: bool = False
    gated_static_m: bool = False
    input_dropout: float = 0.0
    synergy_mode: str = "none"
    m_axis_variant: str = "full"
    block_order: str = "O0"
    m_stage: str = "S0"

    def __post_init__(self):
        if self.m_stage not in ("S0", "S1", "S2", "S3"):
            raise ValueError("Unknown M stage control")
        if self.m_stage != "S0" and not (
                self.block_order == "O2" and self.layers == 2 and self.modality_mixing_mode == "static"
                and self.static_groups == 1 and self.m_axis_variant == "full"
                and not self.gated_static_m and self.synergy_mode == "none"):
            raise ValueError("M stage controls require two O2 blocks with full static mixing")
        if self.block_order not in {"O0", "O1", "O2", "O3"}:
            raise ValueError("block_order must be O0, O1, O2 or O3")
        if self.block_order != "O0" and self.layers not in (2, 3, 4):
            raise ValueError("non-default block order controls require two, three or four layers")
        if self.dataset not in {"iemocap", "meld"}:
            raise ValueError("dataset must be iemocap or meld")
        if min(self.dim, self.layers, self.heads, self.ffn_ratio) < 1 or self.dim % self.heads:
            raise ValueError("positive dimensions required; dim must be divisible by heads")
        if not all(0 <= p < 1 for p in (self.dropout, self.attention_dropout, self.modality_dropout)):
            raise ValueError("dropout probabilities must be in [0, 1)")
        if self.missing_threshold < 0:
            raise ValueError("missing_threshold must be nonnegative")
        if not isinstance(self.separate_auxiliary_mask, bool):
            raise ValueError("separate_auxiliary_mask must be boolean")
        if self.auxiliary_context not in {"projection", "first_l"}:
            raise ValueError("auxiliary_context must be projection or first_l")
        if self.temporal_modalities not in ("tav", "av", "tv", "ta"):
            raise ValueError("temporal_modalities must be tav, av, tv, or ta")
        for name in ("temporal_axis", "speaker_decoupling", "dynamic_modality", "auxiliary_entropy"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.auxiliary_supervision is not None and not isinstance(self.auxiliary_supervision, bool):
            raise ValueError("auxiliary_supervision must be boolean or None")
        for name in ("router_entropy", "fusion_entropy"):
            if getattr(self, name) not in (None, "none", "concat", "bias"):
                raise ValueError(f"{name} must be none, concat, bias, or None")
        if not isinstance(self.temporal_upgrade, bool):
            raise ValueError("temporal_upgrade must be boolean")
        if self.temporal_upgrade and not (self.temporal_axis and self.speaker_decoupling):
            raise ValueError("temporal_upgrade requires the temporal axis and speaker decoupling")
        if type(self.route_groups) is not int or self.route_groups not in (1, 4) or self.dim % self.route_groups:
            raise ValueError("route_groups must be 1 or 4 and divide dim")
        if self.modality_mixing not in (None, "dynamic", "static", "none", "tiny"):
            raise ValueError("modality_mixing must be dynamic, static, none, tiny, or None")
        if self.route_groups != 1 and self.modality_mixing_mode != "dynamic":
            raise ValueError("grouped routing requires dynamic modality mixing")
        if self.modality_embedding not in ("none", "router", "input"):
            raise ValueError("modality_embedding must be none, router, or input")
        if self.modality_embedding == "router" and self.modality_mixing_mode != "dynamic":
            raise ValueError("router modality embeddings require dynamic modality mixing")

        if self.fusion_mode not in ("weighted_sum", "concat", "weighted_concat"):
            raise ValueError("fusion_mode must be weighted_sum, concat, or weighted_concat")
        if self.classifier_head not in ("linear", "mlp"):
            raise ValueError("classifier_head must be linear or mlp")
        if type(self.static_groups) is not int or self.static_groups not in (1, 16, 256) or self.dim % self.static_groups:
            raise ValueError("static_groups must be 1, 16, or 256 and divide dim")
        if self.static_groups != 1 and self.modality_mixing_mode != "static":
            raise ValueError("static_groups requires static signed modality mixing")
        if self.temporal_sharing not in ("shared", "qkv", "gate", "output", "full"):
            raise ValueError("temporal_sharing must be shared, qkv, gate, output, or full")
        if self.temporal_sharing != "shared" and not self.temporal_upgrade:
            raise ValueError("modality-specific temporal parameters require temporal_upgrade")
        if self.ffn_sharing not in ("shared", "modality", "exit", "early", "adapter32"):
            raise ValueError("ffn_sharing must be shared, modality, exit, early, or adapter32")
        if self.temporal_mechanism not in ("none", "speaker_delta", "joint_inter", "joint_query_inter"):
            raise ValueError("unknown temporal mechanism")
        if self.temporal_mechanism != "none" and not (
                self.temporal_axis and self.speaker_decoupling and self.temporal_upgrade
                and self.causal and self.temporal_sharing == "shared"):
            raise ValueError("temporal mechanisms require causal shared upgraded speaker attention")
        if not isinstance(self.speaker_transition, bool):
            raise ValueError("speaker_transition must be boolean")
        if self.speaker_transition and not self.causal:
            raise ValueError("speaker transition requires causal context")
        if not isinstance(self.gated_static_m, bool):
            raise ValueError("gated_static_m must be boolean")
        if self.gated_static_m and (self.modality_mixing_mode != "static" or self.static_groups != 1):
            raise ValueError("gated static M requires single-group static signed mixing")
        if isinstance(self.input_dropout, bool) or not 0 <= self.input_dropout < 1:
            raise ValueError("input_dropout must be in [0, 1)")
        if self.synergy_mode not in ("none", "relay_no_l", "relay_l", "private_l"):
            raise ValueError("unknown synergy_mode")
        if self.synergy_mode != "none" and not (
                self.modality_mixing_mode == "static" and self.static_groups == 1
                and self.route_groups == 1 and self.fusion_mode == "concat"
                and self.classifier_head == "linear" and self.temporal_upgrade
                and self.temporal_axis and self.speaker_decoupling and self.causal
                and self.temporal_sharing == "shared" and self.ffn_sharing == "shared"
                and self.temporal_modalities == "tav" and self.modality_embedding == "none"
                and not self.auxiliary_entropy and not self.use_auxiliary_supervision
                and self.router_entropy_mode == self.fusion_entropy_mode == "none"
                and self.temporal_mechanism == "none" and not self.speaker_transition
                and not self.gated_static_m and self.input_dropout == 0.):
            raise ValueError("synergy requires the isolated causal F1-linear static/shared recipe")
        if self.m_axis_variant not in ("full", "none", "identity", "diagonal", "off_diagonal", "softmax", "gelu_residual", "swiglu_residual"):
            raise ValueError("unknown m_axis_variant")
        if self.m_axis_variant != "full" and not (
                self.modality_mixing_mode == "static" and self.static_groups == 1
                and not self.gated_static_m and self.synergy_mode == "none"):
            raise ValueError("M-axis controls require single-group static mixing without gate or synergy")

    @property
    def modality_mixing_mode(self):
        return ("dynamic" if self.dynamic_modality else "static") if self.modality_mixing is None else self.modality_mixing

    @property
    def use_auxiliary_supervision(self):
        return self.auxiliary_entropy if self.auxiliary_supervision is None else self.auxiliary_supervision

    @property
    def router_entropy_mode(self):
        return ("concat" if self.auxiliary_entropy else "none") if self.router_entropy is None else self.router_entropy

    @property
    def fusion_entropy_mode(self):
        return ("concat" if self.auxiliary_entropy else "none") if self.fusion_entropy is None else self.fusion_entropy

    @property
    def input_dims(self):
        return {"t": 1024, "a": 1582 if self.dataset == "iemocap" else 300, "v": 342}

    @property
    def classes(self):
        return 6 if self.dataset == "iemocap" else 7

    @property
    def speakers(self):
        return 2 if self.dataset == "iemocap" else 9


class SpeakerTemporalMixing(nn.Module):
    """Shared temporal attention, split into same/different-speaker tracks."""

    def __init__(self, config):
        super().__init__()
        d = config.dim
        self.heads, self.causal = config.heads, config.causal
        self.speaker_decoupling = config.speaker_decoupling
        self.temporal_upgrade = config.temporal_upgrade
        self.temporal_modalities = config.temporal_modalities
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        if self.temporal_upgrade:
            self.output_intra = nn.Linear(d, d, bias=False)
            self.output_inter = copy.deepcopy(self.output_intra)
            # Each modality/relation has independent positive head-wise decays.
            # The logarithmic spectrum spans 0.005..0.5, centered on the old 0.05.
            scales = torch.logspace(math.log10(0.005), math.log10(0.5), self.heads)
            self.raw_decay = nn.Parameter(torch.log(torch.expm1(scales)).expand(3, 2, self.heads).clone())
        else:
            self.output = nn.Linear(d, d, bias=False)
            self.raw_decay = nn.Parameter(torch.full((2 if self.speaker_decoupling else 1,), math.log(math.expm1(0.05))))
        self.gate = nn.Linear(3 * d, 1) if self.speaker_decoupling else None
        self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, value, available, speakers):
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
            return self._residual(value, update, available)
        same = (speakers @ speakers.transpose(1, 2)) > 0.5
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
        # No partner-speaker history: preserve the same-speaker path's full weight.
        gate = torch.where(~has_keys[1], torch.ones_like(gate), gate)
        gate = torch.where(~has_keys[0], torch.zeros_like(gate), gate)
        update = gate * tracks[0] + (1 - gate) * tracks[1]
        update = update.reshape(b, modalities, length, d).permute(0, 2, 1, 3)
        return self._residual(value, update, available)

    def _residual(self, value, update, available):
        update = self.dropout(update)
        if self.temporal_modalities != "tav":
            enabled = update.new_tensor([m in self.temporal_modalities for m in MODALITIES])
            update = update * enabled.view(1, 1, 3, 1)
        return (value + update) * available.unsqueeze(-1)


class MaskedTemporalIdentity(nn.Module):
    """Remove temporal computation and its parameters, retaining the input mask."""

    def forward(self, value, available, speakers):
        return value * available.unsqueeze(-1)


class DynamicModalityMixing(nn.Module):
    """Generate a row-normalized target-by-source 3x3 matrix per utterance."""

    def __init__(self, config):
        super().__init__()
        d = config.dim
        self.entropy_mode = config.router_entropy_mode
        self.auxiliary_entropy = self.entropy_mode == "concat"
        self.groups = config.route_groups
        self.norm = nn.LayerNorm(d)
        self.router = nn.Sequential(nn.Linear(3 * d + (6 if self.auxiliary_entropy else 3), d), nn.GELU(), nn.Linear(d, 9 * self.groups))
        self.value = nn.Linear(d, d, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        if self.entropy_mode == "bias":
            self.raw_entropy_bias = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))

    def forward(self, value, available, uncertainty, modality_embed=None):
        x = self.norm(value) * available.unsqueeze(-1)
        router_x = x if modality_embed is None else (x + modality_embed) * available.unsqueeze(-1)
        if self.auxiliary_entropy:
            context = torch.cat((router_x.flatten(-2), uncertainty.detach().to(x.dtype), available.to(x.dtype)), dim=-1)
        else:
            context = torch.cat((router_x.flatten(-2), available.to(x.dtype)), dim=-1)
        score_shape = (*value.shape[:2], 3, 3) if self.groups == 1 else (*value.shape[:2], self.groups, 3, 3)
        scores = self.router(context).reshape(score_shape)
        if self.entropy_mode == "bias":
            entropy = uncertainty.detach().to(scores.dtype).unsqueeze(-2)
            if self.groups != 1:
                entropy = entropy.unsqueeze(-2)
            scores = scores - F.softplus(self.raw_entropy_bias) * entropy
        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)
        if self.groups != 1:
            allowed = allowed.unsqueeze(-3)
        route = masked_softmax(scores, allowed)
        transformed = self.value(x)
        if self.groups == 1:
            update = route @ transformed
        else:
            grouped = transformed.reshape(*value.shape[:2], 3, self.groups, value.size(-1) // self.groups).transpose(-3, -2)
            update = (route @ grouped).transpose(-3, -2).reshape_as(value)
        return (value + self.dropout(update)) * available.unsqueeze(-1), route


class StaticModalityMixing(nn.Module):
    """A shared signed Linear(3,3) per block; returned weights are not normalized."""

    def __init__(self, config):
        super().__init__()
        self.groups = config.static_groups
        self.disable_tv = False
        self.norm = nn.LayerNorm(config.dim)
        mixer = nn.Linear(3, 3, bias=False)
        if self.groups == 1:
            self.mixer = mixer
        else:
            # Copy the one legacy matrix without consuming additional RNG draws.
            self.group_weights = nn.Parameter(mixer.weight.detach().unsqueeze(0).expand(self.groups, -1, -1).clone())
            self.register_buffer("initial_mixer_weight", mixer.weight.detach().clone())
        self.value = nn.Linear(config.dim, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, value, available, uncertainty):
        x = self.norm(value) * available.unsqueeze(-1)
        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)
        if self.disable_tv:
            allowed[..., 0, 2] = False
            allowed[..., 2, 0] = False
        if self.groups == 1:
            route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed
            update = route @ self.value(x)
        else:
            route = self.group_weights.expand(*value.shape[:2], -1, -1, -1) * allowed.unsqueeze(-3)
            transformed = self.value(x)
            grouped = transformed.reshape(*value.shape[:2], 3, self.groups, value.size(-1) // self.groups).transpose(-3, -2)
            # The fixed shared reference preserves the original GEMM exactly at
            # initialization; independent group deltas are initially zero.
            reference = self.initial_mixer_weight.expand(*value.shape[:2], 3, 3) * allowed
            delta = (self.group_weights - self.initial_mixer_weight).expand(*value.shape[:2], -1, -1, -1)
            delta = delta * allowed.unsqueeze(-3)
            update = reference @ transformed + (delta @ grouped).transpose(-3, -2).reshape_as(value)
        return (value + self.dropout(update)) * available.unsqueeze(-1), route


class TinySignedModalityMixing(StaticModalityMixing):
    """A bounded signed correction to static mixing from nine pre-LN descriptors."""

    def __init__(self, config):
        super().__init__(config)
        # Extra initialization must not change the seeded static model's main
        # parameters or the later forward dropout draws.
        with torch.random.fork_rng(devices=[]):
            self.tiny_net = nn.Sequential(nn.Linear(9, 32), nn.GELU(), nn.Linear(32, 9))
        nn.init.zeros_(self.tiny_net[-1].weight)
        nn.init.zeros_(self.tiny_net[-1].bias)

    def forward(self, value, available, uncertainty):
        present = available.to(value.dtype)
        masked = value * present.unsqueeze(-1)
        # vector_norm has a finite zero gradient at zero, unlike sqrt(mean(x²)).
        rms = torch.linalg.vector_norm(masked.float(), dim=-1) / math.sqrt(value.size(-1))
        cosine = torch.stack([
            F.cosine_similarity(masked[:, :, left].float(), masked[:, :, right].float(), dim=-1, eps=1e-8)
            * (available[:, :, left] & available[:, :, right])
            for left, right in ((0, 1), (0, 2), (1, 2))
        ], dim=-1)
        descriptors = torch.cat((rms.to(value.dtype), cosine.to(value.dtype), present), dim=-1)
        correction = .1 * torch.tanh(self.tiny_net(descriptors).reshape(*value.shape[:2], 3, 3))
        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)
        route = (self.mixer.weight.expand(*value.shape[:2], 3, 3) + correction) * allowed
        x = self.norm(value) * available.unsqueeze(-1)
        update = route @ self.value(x)
        return (value + self.dropout(update)) * available.unsqueeze(-1), route


class MaskedModalityIdentity(nn.Module):
    """Bypass only the intermediate M update; final aggregation remains intact."""

    def forward(self, value, available, uncertainty):
        route = value.new_zeros(*value.shape[:2], 3, 3)
        return value * available.unsqueeze(-1), route


class DialogueMixerBlock(nn.Module):
    def __init__(self, config, reverse=False, is_last=False, is_first=False):
        super().__init__()
        self.reverse = reverse
        self.ffn_sharing = config.ffn_sharing
        if config.ffn_sharing == "exit":
            self.ffn_sharing = "modality" if is_last else "shared"
        elif config.ffn_sharing == "early":
            self.ffn_sharing = "modality" if is_first else "shared"
        if config.temporal_mechanism != "none":
            from .temporal_mechanisms import SpeakerBaselineDeviation, JointInterTemporalMixing
            temporal_class = (SpeakerBaselineDeviation if config.temporal_mechanism == "speaker_delta"
                              else JointInterTemporalMixing)
            self.temporal = temporal_class(config)
        elif config.temporal_sharing == "shared":
            self.temporal = SpeakerTemporalMixing(config) if config.temporal_axis else MaskedTemporalIdentity()
        else:
            from .temporal_specialization import ModalitySpecificTemporalMixing
            self.temporal = ModalitySpecificTemporalMixing(config)
        modality_class = {"dynamic": DynamicModalityMixing, "static": StaticModalityMixing,
                          "tiny": TinySignedModalityMixing, "none": MaskedModalityIdentity}[config.modality_mixing_mode]
        if config.gated_static_m:
            from .gated_modality import GatedSignedModalityMixing
            modality_class = GatedSignedModalityMixing
        self.modality = MaskedModalityIdentity() if config.modality_mixing_mode == "none" else modality_class(config)
        if config.m_axis_variant != "full":
            from .m_axis_controls import make_m_axis_control
            self.modality = make_m_axis_control(self.modality, config.m_axis_variant)
        self.norm = nn.LayerNorm(config.dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.dim, config.ffn_ratio * config.dim), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.ffn_ratio * config.dim, config.dim),
            nn.Dropout(config.dropout),
        )
        if self.ffn_sharing == "modality":
            # Clone only after constructing the original shared path so later
            # blocks, M mixing and the classifier consume the same RNG draws.
            self.norm = nn.ModuleList(copy.deepcopy(self.norm) for _ in MODALITIES)
            self.ffn = nn.ModuleList(copy.deepcopy(self.ffn) for _ in MODALITIES)
        elif self.ffn_sharing == "adapter32":
            # Preserve later backbone/classifier initialization while giving
            # each modality an independent bias-free, zero-output adapter.
            with torch.random.fork_rng(devices=[]):
                self.adapters = nn.ModuleList(
                    nn.Sequential(nn.Linear(config.dim, 32, bias=False), nn.GELU(),
                                  nn.Linear(32, config.dim, bias=False)) for _ in MODALITIES)
            for adapter in self.adapters:
                nn.init.zeros_(adapter[2].weight)

    def _feature_update(self, value):
        if self.ffn_sharing != "modality":
            normalized = self.norm(value)
            update = self.ffn(normalized)
            if self.ffn_sharing == "adapter32":
                update = update + torch.stack([adapter(normalized[:, :, modality])
                                               for modality, adapter in enumerate(self.adapters)], dim=2)
            return update
        # Splitting affine kernels by modality preserves the copied function;
        # float32 GEMMs may differ from the shared kernel by rounding ULPs.
        normalized = torch.stack([norm(value[:, :, modality])
                                  for modality, norm in enumerate(self.norm)], dim=2)
        hidden = torch.stack([branch[1](branch[0](normalized[:, :, modality]))
                              for modality, branch in enumerate(self.ffn)], dim=2)
        # Apply each dropout once to the complete [B,L,3,*] tensor, preserving
        # the shared path's mask layout and random-number consumption.
        hidden = self.ffn[0][2](hidden)
        update = torch.stack([branch[3](hidden[:, :, modality])
                              for modality, branch in enumerate(self.ffn)], dim=2)
        return self.ffn[0][4](update)

    def forward(self, value, available, speakers, uncertainty, temporal_done=False, modality_embed=None):
        modality_args = () if modality_embed is None else (modality_embed,)
        if temporal_done:
            if self.reverse:
                raise ValueError("only the first L-first block can reuse a temporal result")
            value, route = self.modality(value, available, uncertainty, *modality_args)
        elif self.reverse:
            value, route = self.modality(value, available, uncertainty, *modality_args)
            value = self.temporal(value, available, speakers)
        else:
            value = self.temporal(value, available, speakers)
            value, route = self.modality(value, available, uncertainty, *modality_args)
        value = (value + self._feature_update(value)) * available.unsqueeze(-1)
        return value, route


class DialogueMMMixer(nn.Module):
    def __init__(self, config: MixerConfig):
        super().__init__()
        if type(self) is DialogueMMMixer and config.synergy_mode != "none":
            raise ValueError("use build_model for synergy configurations")
        self.config = config
        self.projections = nn.ModuleDict({
            m: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, config.dim), nn.GELU(), nn.Dropout(config.dropout))
            for m, width in config.input_dims.items()
        })
        self.input_feature_dropout = nn.Dropout(config.input_dropout)
        # Both supported head positions precede all cross-modal mixing.
        self.weighted_fusion = config.fusion_mode != "concat"
        self.uses_entropy = config.router_entropy_mode != "none" or (self.weighted_fusion and config.fusion_entropy_mode != "none")
        self.uses_auxiliary_heads = config.use_auxiliary_supervision or self.uses_entropy
        # Keep dormant heads in explicit A0 so A0/A1 have identical seeded main weights.
        self.auxiliary = nn.ModuleDict({m: nn.Linear(config.dim, config.classes) for m in MODALITIES}) if config.auxiliary_entropy or self.uses_auxiliary_heads else None
        if config.block_order in {"O2", "O3"} and self.uses_auxiliary_heads and config.auxiliary_context == "first_l":
            raise ValueError("M-first blocks cannot reuse first-L auxiliary context")
        reverse_pattern = {"O0": (False, True), "O1": (False, False),
                           "O2": (True, True), "O3": (True, False)}[config.block_order]
        self.blocks = nn.ModuleList(DialogueMixerBlock(config, reverse=reverse_pattern[i % 2],
                                                       is_last=i == config.layers - 1, is_first=i == 0)
                                    for i in range(config.layers))
        # Replace after construction to preserve initialization of the remaining parameters.
        if config.m_stage in ("S1", "S3"):
            self.blocks[1 if config.m_stage == "S1" else 0].modality = MaskedModalityIdentity()
        elif config.m_stage == "S2":
            self.blocks[1].modality.disable_tv = True
        if self.weighted_fusion:
            self.aggregate_norm = nn.LayerNorm(config.dim)
            self.aggregate_score = nn.Sequential(nn.Linear(config.dim + (2 if config.fusion_entropy_mode == "concat" else 1), config.dim // 2 or 1), nn.GELU(), nn.Linear(config.dim // 2 or 1, 1, bias=False))
        fusion_width = config.dim if config.fusion_mode == "weighted_sum" else 3 * config.dim
        if config.classifier_head == "linear":
            self.classifier = nn.Linear(fusion_width, config.classes)
        else:
            self.classifier_norm = nn.LayerNorm(fusion_width)
            self.classifier = nn.Sequential(nn.Linear(fusion_width, config.dim), nn.GELU(),
                                            nn.Dropout(config.dropout), nn.Linear(config.dim, config.classes))
        if self.weighted_fusion and config.fusion_entropy_mode == "bias":
            self.raw_entropy_bias = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        if config.modality_embedding != "none":
            self.modality_embed = nn.Parameter(torch.zeros(1, 1, 3, config.dim))
        if config.speaker_transition:
            from .speaker_transition import SpeakerIndexedTransition
            self.speaker_transition = SpeakerIndexedTransition(config.classes)

    def _drop_modalities(self, available):
        if not self.training or self.config.modality_dropout == 0:
            return available
        # Drop one currently present modality on 10% of eligible utterances, never the last one.
        eligible = available.sum(-1) > 1
        selected = (torch.rand(available.shape[:2], device=available.device) < self.config.modality_dropout) & eligible
        choice = torch.rand(available.shape, device=available.device).masked_fill(~available, -1).argmax(-1)
        removed = F.one_hot(choice, 3).bool() & selected.unsqueeze(-1)
        return available & ~removed

    def forward(self, batch, *, dropped_available_override=None):
        valid = batch["umask"].bool()
        speakers = batch["qmask"]
        if valid.ndim != 2 or speakers.shape != (*valid.shape, self.config.speakers):
            raise ValueError("expected umask[B,L] and qmask[B,L,N_spk]")
        if not torch.isfinite(speakers).all():
            raise ValueError("nonfinite speaker mask")
        onehot = ((speakers == 0) | (speakers == 1)).all(-1) & (speakers.sum(-1) == 1)
        if not onehot[valid].all():
            raise ValueError("each valid utterance must have one speaker")
        provided_physical = batch.get("physical_available")
        if provided_physical is not None:
            if (not torch.is_tensor(provided_physical) or provided_physical.shape != (*valid.shape, 3)
                    or provided_physical.device != valid.device or provided_physical.is_complex()
                    or not ((provided_physical == 0) | (provided_physical == 1)).all()):
                raise ValueError("physical_available must be a binary tensor with shape [B,L,3]")
            provided_physical = provided_physical.bool()
            if provided_physical[~valid].any():
                raise ValueError("physical_available must be false at padding positions")
        raw, presence = [], []
        for modality in MODALITIES:
            value = batch[modality]
            if value.shape != (*valid.shape, self.config.input_dims[modality]):
                raise ValueError(f"invalid {modality} input shape: {tuple(value.shape)}")
            if not torch.isfinite(value[valid]).all():
                raise ValueError(f"nonfinite {modality} feature")
            value = torch.where(valid.unsqueeze(-1), value, torch.zeros_like(value))
            raw.append(value)
            presence.append((torch.linalg.vector_norm(value.float(), dim=-1) > self.config.missing_threshold) & valid)
        physical = torch.stack(presence, dim=-1) if provided_physical is None else provided_physical
        if dropped_available_override is None:
            dropped = self._drop_modalities(physical)
        else:
            dropped = dropped_available_override
            if (not torch.is_tensor(dropped) or dropped.dtype != torch.bool
                    or dropped.shape != physical.shape or dropped.device != physical.device
                    or (dropped & ~physical).any()
                    or ((physical.any(-1)) & ~dropped.any(-1)).any()):
                raise ValueError("dropped override must retain a physical modality on each nonempty utterance")
        auxiliary_available = physical if self.config.separate_auxiliary_mask else dropped
        # Physical presence is measured on raw features above, before feature
        # augmentation. Feature dropout never turns a present modality missing.
        projected = [self.projections[m](self.input_feature_dropout(value)) * physical[..., i, None]
                     for i, (m, value) in enumerate(zip(MODALITIES, raw))]
        hidden = torch.stack(projected, dim=2)
        if self.config.modality_embedding == "input":
            hidden = (hidden + self.modality_embed) * physical.unsqueeze(-1)
        speakers = speakers.to(hidden.dtype)
        auxiliary_hidden = aux_logits = uncertainty = routing_uncertainty = None
        contextual = self.uses_auxiliary_heads and self.config.auxiliary_context == "first_l"
        if self.uses_auxiliary_heads:
            auxiliary_hidden = hidden * auxiliary_available.unsqueeze(-1)
            if contextual:
                auxiliary_hidden = self.blocks[0].temporal(auxiliary_hidden, auxiliary_available, speakers)
            aux_logits = torch.stack([self.auxiliary[m](auxiliary_hidden[:, :, i]) for i, m in enumerate(MODALITIES)], dim=2)
            aux_logits = aux_logits * auxiliary_available.unsqueeze(-1)
            if self.uses_entropy:
                uncertainty = normalized_entropy(aux_logits)
                uncertainty = torch.where(auxiliary_available, uncertainty, torch.ones_like(uncertainty))
                routing_uncertainty = torch.where(dropped, uncertainty, torch.ones_like(uncertainty))
        # Share first-L parameters but retain distinct key/query masks in the two branches.
        # Evaluation (or a batch without modality dropout) reuses one temporal pass.
        if contextual and torch.equal(auxiliary_available, dropped):
            hidden = auxiliary_hidden
        elif contextual:
            hidden = self.blocks[0].temporal(hidden * dropped.unsqueeze(-1), dropped, speakers)
        else:
            hidden = hidden * dropped.unsqueeze(-1)
        routes = []
        for index, block in enumerate(self.blocks):
            embedding = {"modality_embed": self.modality_embed} if self.config.modality_embedding == "router" else {}
            hidden, route = block(hidden, dropped, speakers, routing_uncertainty,
                                  temporal_done=contextual and index == 0, **embedding)
            routes.append(route)
        weights = None
        if self.weighted_fusion:
            x = self.aggregate_norm(hidden) * dropped.unsqueeze(-1)
            if self.config.fusion_entropy_mode == "concat":
                context = torch.cat((x, routing_uncertainty.detach().to(x.dtype).unsqueeze(-1), dropped.to(x.dtype).unsqueeze(-1)), dim=-1)
            else:
                context = torch.cat((x, dropped.to(x.dtype).unsqueeze(-1)), dim=-1)
            scores = self.aggregate_score(context).squeeze(-1)
            if self.config.fusion_entropy_mode == "bias":
                scores = scores - F.softplus(self.raw_entropy_bias) * routing_uncertainty.detach().to(scores.dtype)
            weights = masked_softmax(scores, dropped)
            weighted = weights.unsqueeze(-1) * hidden
            fused = weighted.sum(2) if self.config.fusion_mode == "weighted_sum" else weighted.flatten(-2)
        else:
            fused = (hidden * dropped.unsqueeze(-1)).flatten(-2)
        classifier_features = fused
        if self.config.classifier_head == "mlp":
            classifier_features = self.classifier_norm(classifier_features)
            if self.config.fusion_mode != "weighted_sum":
                block_mask = dropped.unsqueeze(-1).expand(-1, -1, -1, self.config.dim).flatten(-2)
                classifier_features = classifier_features * block_mask
        logits = self.classifier(classifier_features) * valid.unsqueeze(-1)
        if self.config.speaker_transition:
            logits = self.speaker_transition(logits, valid, speakers)
        output = {"logits": logits, "aux_logits": aux_logits, "uncertainty": uncertainty,
                "available": dropped, "dropped_available": dropped, "physical_available": physical, "umask": valid,
                "auxiliary_available": auxiliary_available,
                "auxiliary_hidden": auxiliary_hidden, "routing_uncertainty": routing_uncertainty,
                "hidden": hidden, "fused": fused, "weights": weights, "routes": torch.stack(routes)}
        if not self.config.use_auxiliary_supervision and aux_logits is not None:
            output["auxiliary_supervision"] = False
        return output


def build_model(config: MixerConfig):
    if config.synergy_mode == "none":
        return DialogueMMMixer(config)
    from .synergy import SynergyDialogueMMMixer
    return SynergyDialogueMMMixer(config)
