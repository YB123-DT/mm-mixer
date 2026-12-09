# Source: vendor/iemocap/factorized_mixer/model.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/iemocap/factorized_mixer/model.py:321
class MixerBlock(nn.Module):
    def __init__(self, k=6, d=256, routed=False, hidden=1536, reverse=False, use_sub=True, use_mod=True, use_ffn=True, layer_scale=None, sub_expansion=2, modal_expansion=None):
        super().__init__()
        if int(sub_expansion) < 1:
            raise ValueError("subspace expansion must be positive")
        self.norm_sub = nn.LayerNorm(d)
        sub_hidden = k * int(sub_expansion)
        self.sub = nn.Sequential(nn.Linear(k, sub_hidden), nn.GELU(), nn.Linear(sub_hidden, k))
        self.norm_mod = nn.LayerNorm(d)
        if routed and modal_expansion is not None:
            modal_hidden = 3 * int(modal_expansion)
            self.route = nn.Sequential(
                nn.Linear(3, modal_hidden, bias=False),
                nn.GELU(),
                nn.Linear(modal_hidden, 3, bias=False),
            )
        else:
            self.route = nn.Linear(3, 3, bias=False) if routed else nn.Identity()
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.reverse = reverse
        self.use_sub, self.use_mod, self.use_ffn = use_sub, use_mod, use_ffn
        if layer_scale == "learnable":
            self.alpha_sub = nn.Parameter(torch.full((d,), 0.1)); self.alpha_mod = nn.Parameter(torch.full((d,), 0.1)); self.alpha_ffn = nn.Parameter(torch.full((d,), 0.1))
        else:
            self.register_buffer("alpha_sub", torch.full((d,), float(layer_scale or 1.0))); self.register_buffer("alpha_mod", torch.full((d,), float(layer_scale or 1.0))); self.register_buffer("alpha_ffn", torch.full((d,), float(layer_scale or 1.0)))

    def forward(self, z):
        # z: [B, M, K, D]. Mix K within each modality, then M at each K.
        def subspace(value):
            x = self.norm_sub(value).transpose(-1, -2)
            return value + self.sub(x).transpose(-1, -2)
        def modality(value):
            x = self.norm_mod(value).permute(0, 2, 3, 1)
            x = self.route(x).permute(0, 3, 1, 2)
            return value + x
        if self.reverse:
            if self.use_mod: z = z + self.alpha_mod.view(1,1,1,-1) * (modality(z)-z)
            if self.use_sub: z = z + self.alpha_sub.view(1,1,1,-1) * (subspace(z)-z)
        else:
            if self.use_sub: z = z + self.alpha_sub.view(1,1,1,-1) * (subspace(z)-z)
            if self.use_mod: z = z + self.alpha_mod.view(1,1,1,-1) * (modality(z)-z)
        return z + self.alpha_ffn.view(1,1,1,-1) * self.ffn(self.norm_ffn(z)) if self.use_ffn else z


# vendor/iemocap/factorized_mixer/model.py:366
class FactorizedMixerEncoder(nn.Module):
    def __init__(self, dropout=.1, layers=2, routed=False, alternating=False, context=None, hidden=1536, token_count=6, token_dim=256, use_sub=True, use_mod=True, use_ffn=True, layer_scale=None, fusion_dim=256, sub_expansion=2, modal_expansion=None):
        super().__init__(); self.token_count=token_count; self.token_dim=token_dim
        self.fusion_dim = int(fusion_dim)
        self.split = nn.Linear(self.fusion_dim, token_count * token_dim)
        self.blocks = nn.ModuleList(MixerBlock(token_count, token_dim, routed, hidden=hidden, reverse=alternating and i % 2 == 1, use_sub=use_sub, use_mod=use_mod, use_ffn=use_ffn, layer_scale=layer_scale, sub_expansion=sub_expansion, modal_expansion=modal_expansion) for i in range(layers))
        self.output_projection = nn.Linear(token_dim, self.fusion_dim) if token_dim != self.fusion_dim else nn.Identity()
        self.output_adapter = nn.Identity(); object.__setattr__(self, "_forward_context", context)

    def forward(self, x):
        b, m, _ = x.shape
        z = self.split(x).reshape(b, 3, self.token_count, self.token_dim)
        for block in self.blocks: z = block(z)
        grouped = self.output_projection(self.output_adapter(z.mean(dim=2)))
        post_refinement = getattr(self, "post_refinement", None)
        if post_refinement is not None:
            grouped = post_refinement(grouped)
        self._forward_context.grouped = grouped
        cross = getattr(self, "cross", None)
        if cross is not None:
            cross_input = grouped
            if getattr(self, "cross_input_source", "grouped") == "raw_aux":
                cross_input = self._forward_context.raw_aux
                if cross_input is None:
                    raise RuntimeError("raw auxiliary features were not captured before Mixer encoding")
            self._forward_context.residual = cross(cross_input)
            self._forward_context.components = cross.decomposed(cross_input)
        return grouped

