# Source: vendor/meld/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/meld/multiattn.py:2193
def encode_modalities(self, features, labels=None, apply_text_dropout=True):
    if getattr(self, "fusion_mode", "hierarchical") != "hierarchical":
        raise ValueError("encode_modalities is only defined for hierarchical fusion mode")

    if apply_text_dropout:
        features = self._apply_text_dropout(features)
    projected = {}
    quality_scores = {}

    base_feature = features[list(features.keys())[0]]
    batch_size = base_feature.size(0)
    device = base_feature.device

    for m in self.modalities:
        if m in features:
            projected[m] = self.proj[m](features[m])
            projected[m] = self.feature_selectors[m](projected[m])
            quality_scores[m] = self.assess_modality_quality(features[m], m)
        else:
            projected[m] = torch.zeros(batch_size, self.fusion_dim, device=device)
            quality_scores[m] = torch.tensor(0.1, device=device)

    projected_raw = None
    if getattr(self, "aux_from_raw_projected", False):
        projected_raw = {m: projected[m].clone() for m in self.modalities}

    if len(self.modalities) > 1 and hasattr(self, "feature_aligners"):
        aligned_features = {}
        for i, m1 in enumerate(self.modalities):
            aligned_features[m1] = projected[m1]
            for m2 in self.modalities[i + 1 :]:
                key = f"{m1}_{m2}"
                if key in self.feature_aligners:
                    aligned, _ = self.feature_aligners[key](projected[m1], projected[m2])
                    aligned_features[m1] = (
                        aligned_features[m1] * self.align_self_weight
                        + aligned * (1.0 - self.align_self_weight)
                    )
        projected = aligned_features

    modality_list = [projected[m] for m in self.modalities]

    cc_bias = None
    if getattr(self, "use_class_conditional", False):
        if labels is not None:
            cc_bias = self.class_modality_bias[labels]
        else:
            concat_all = torch.cat(modality_list, dim=-1)
            pred_logits = self.class_predictor(concat_all)
            pred_probs = F.softmax(pred_logits, dim=-1)
            cc_bias = pred_probs @ self.class_modality_bias

    projected_pre_gate = None
    if getattr(self, "aux_from_projected", False):
        projected_pre_gate = {m: projected[m].clone() for m in self.modalities}

    if self.use_tguided_router_fusion:
        block_out = self.router_fusion_block(projected, modality_bias=cc_bias)
        self._fusion_weights = block_out["route_weights"]
        self._context_weights = block_out["context_weights"]
        gated = block_out["refined"]
    else:
        fused_context, fusion_weights = self.adaptive_fusion(modality_list, bias=cc_bias)
        self._fusion_weights = fusion_weights
        self._context_weights = None

        gated = {}
        if getattr(self, "merge_info_gate", False):
            for m in self.modalities:
                if isinstance(self.gates[m], nn.Sequential) and isinstance(self.gates[m][0], nn.Identity):
                    gated[m] = projected[m]
                else:
                    gated[m] = self.gates[m](projected[m], fused_context)
        elif getattr(self, "use_aitm", False):
            for m in self.modalities:
                projected[m] = self.info_gates[m](projected[m], fused_context)
            for m in ["t"]:
                combined = torch.cat([projected[m], fused_context], dim=-1)
                if isinstance(self.gates[m], nn.Sequential) and isinstance(self.gates[m][0], nn.Identity):
                    gated[m] = projected[m]
                else:
                    gate = self.gates[m](combined)
                    gated[m] = projected[m] * gate + projected[m] * 0.1
            for m in ["a", "v"]:
                combined = torch.cat([projected[m], gated["t"], fused_context], dim=-1)
                if isinstance(self.gates[m], nn.Sequential) and isinstance(self.gates[m][0], nn.Identity):
                    gated[m] = projected[m]
                else:
                    gate = self.gates[m](combined)
                    gated[m] = projected[m] * gate + projected[m] * 0.1
        else:
            for m in self.modalities:
                projected[m] = self.info_gates[m](projected[m], fused_context)
            for m in self.modalities:
                combined = torch.cat([projected[m], fused_context], dim=-1)
                if isinstance(self.gates[m], nn.Sequential) and isinstance(self.gates[m][0], nn.Identity):
                    gated[m] = projected[m]
                else:
                    gate = self.gates[m](combined)
                    gated[m] = projected[m] * gate + projected[m] * 0.1

    return {
        "gated": gated,
        "projected_raw": projected_raw,
        "projected_pre_gate": projected_pre_gate,
        "quality_scores": quality_scores,
    }


# vendor/meld/multiattn.py:2301
def classify_from_gated(
    self,
    gated,
    projected_raw=None,
    projected_pre_gate=None,
    return_attention=False,
    return_hidden=False,
    labels=None,
):
    cross_out = []
    attentions = {}

    if len(self.modalities) > 1 and self.cross_attn is not None:
        for q_mod in self.modalities:
            others = []
            for m in self.modalities:
                if m != q_mod:
                    feat = gated[m].mean(dim=1) if len(gated[m].shape) == 3 else gated[m]
                    others.append(feat)
            if others:
                kv = torch.stack(others, dim=1)
                q_seq = gated[q_mod].unsqueeze(1) if len(gated[q_mod].shape) == 2 else gated[q_mod]
                if isinstance(self.cross_attn[q_mod], nn.Sequential) and isinstance(
                    self.cross_attn[q_mod][0], IdentityAttention
                ):
                    attn_out, attn_weights = q_seq, None
                else:
                    attn_out, attn_weights = self.cross_attn[q_mod](query=q_seq, key=kv, value=kv)
                attentions[q_mod] = attn_weights
                cross_out.append(attn_out + q_seq * 0.2)
            else:
                q_seq = gated[q_mod].unsqueeze(1) if len(gated[q_mod].shape) == 2 else gated[q_mod]
                cross_out.append(q_seq)
                attentions[q_mod] = None
    else:
        for m in self.modalities:
            mod_feat = gated[m].unsqueeze(1) if len(gated[m].shape) == 2 else gated[m]
            cross_out.append(mod_feat)
            attentions[m] = None

    fused_rep = torch.cat(cross_out, dim=1)
    transformed = self.transformer_encoder(fused_rep)
    batch_size = transformed.size(0)
    q = self.pool_queries.expand(batch_size, -1, -1)
    pooled, pool_weights = self.pool(q, transformed, transformed)
    pooled_flat = pooled.reshape(batch_size, -1)
    features_fused = self.feature_integrator(pooled_flat)

    early_modalities = []
    for modality in self.modalities:
        modality_tap = gated[modality]
        if modality_tap.ndim == 3:
            modality_tap = modality_tap.mean(dim=1)
        early_modalities.append(modality_tap)
    self._layerwise_taps = {
        "early": torch.stack(early_modalities, dim=1).mean(dim=1),
        "middle": transformed.mean(dim=1),
        "late": features_fused,
    }
    routes = (
        self.layerwise_spec.routes
        if self.layerwise_spec is not None
        else ("late", "late", "late")
    )
    all_logits = [
        classifier(self._layerwise_taps[route])
        for classifier, route in zip(self.classifiers, routes)
    ]
    stacked = torch.stack(all_logits)
    self._head_logits = stacked
    logits = stacked.mean(dim=0)
    self._head_variance = stacked.var(dim=0).mean(dim=-1)

    if projected_raw is not None:
        aux_source = projected_raw
    elif projected_pre_gate is not None:
        aux_source = projected_pre_gate
    else:
        aux_source = gated

    aux_logits = {}
    for m in self.modalities:
        mod_feat = aux_source[m]
        if len(mod_feat.shape) == 3:
            mod_feat = mod_feat.mean(dim=1)
        aux_logits[m] = self.mod_classifiers[m](mod_feat)

    contrastive_loss = None
    if self.training and getattr(self, "use_contrastive", False) and labels is not None:
        contrastive_loss = self.contrastive(features_fused, labels)

    if return_attention:
        result = (logits, aux_logits, attentions, pool_weights, contrastive_loss)
        return result + (features_fused,) if return_hidden else result

    if contrastive_loss is not None:
        result = (logits, aux_logits, contrastive_loss)
        return result + (features_fused,) if return_hidden else result

    result = (logits, aux_logits)
    return result + (features_fused,) if return_hidden else result


# vendor/meld/multiattn.py:2403
def forward(self, features, return_attention=False, return_hidden=False, labels=None):
    features = self._apply_text_dropout(features)

    # ── Concat fusion shortcut ──
    if getattr(self, "fusion_mode", "hierarchical") == "concat":
        projected = {}
        base_feature = features[list(features.keys())[0]]
        for m in self.modalities:
            if m in features:
                projected[m] = self.proj[m](features[m])
                projected[m] = self.feature_selectors[m](projected[m])
            else:
                projected[m] = torch.zeros(
                    base_feature.size(0), self.fusion_dim, device=base_feature.device
                )
        concat_feats = torch.cat([projected[m] for m in self.modalities], dim=-1)
        features_fused = self.concat_fusion(concat_feats)

        all_logits = []
        for classifier in self.classifiers:
            all_logits.append(classifier(features_fused))
        stacked = torch.stack(all_logits)
        logits = stacked.mean(dim=0)
        self._head_variance = stacked.var(dim=0).mean(dim=-1)

        # Aux classifiers on projected features
        aux_logits = {}
        for m in self.modalities:
            aux_logits[m] = self.mod_classifiers[m](projected[m])

        contrastive_loss = None
        if self.training and getattr(self, 'use_contrastive', False) and labels is not None:
            contrastive_loss = self.contrastive(features_fused, labels)

        if return_attention:
            result = (logits, aux_logits, {}, None, contrastive_loss)
            return result + (features_fused,) if return_hidden else result
        if contrastive_loss is not None:
            result = (logits, aux_logits, contrastive_loss)
            return result + (features_fused,) if return_hidden else result
        return logits

    # ── Logit-gate fusion shortcut ──
    if getattr(self, "fusion_mode", "hierarchical") == "logit_gate":
        projected = {}
        base_feature = features[list(features.keys())[0]]
        for m in self.modalities:
            if m in features:
                projected[m] = self.proj[m](features[m])
                projected[m] = self.feature_selectors[m](projected[m])
            else:
                projected[m] = torch.zeros(
                    base_feature.size(0), self.fusion_dim, device=base_feature.device
                )
        # Per-modality logits
        mod_logits = {m: self.mod_classifiers[m](projected[m]) for m in self.modalities}
        T_logits = mod_logits['t']

        # Gate: concat all projected features → per-sample gate for each non-T modality
        concat_all = torch.cat([projected[m] for m in self.modalities], dim=-1)
        gates = self.logit_gate_net(concat_all)  # (B, M-1)

        # Apply corrections: final = T + Σ λ_m * (M_logits - T_logits)
        logits = T_logits
        gate_idx = 0
        for m in self.modalities:
            if m == 't':
                continue
            lam = gates[:, gate_idx:gate_idx+1]  # (B, 1)
            delta = mod_logits[m] - T_logits
            logits = logits + lam * delta
            gate_idx += 1

        # Build pseudo 3-head output for compatibility
        stacked = torch.stack([logits, logits, logits])
        self._head_variance = torch.zeros_like(logits[:, 0])

        aux_logits = mod_logits
        contrastive_loss = None
        if self.training and getattr(self, 'use_contrastive', False) and labels is not None:
            contrastive_loss = self.contrastive(
                torch.cat([projected[m] for m in self.modalities], dim=-1), labels)

        if return_attention:
            result = (stacked.mean(dim=0), aux_logits, {}, None, contrastive_loss)
            return result + (None,) if return_hidden else result
        if contrastive_loss is not None:
            result = (stacked.mean(dim=0), aux_logits, contrastive_loss)
            return result + (None,) if return_hidden else result
        return stacked.mean(dim=0)

    stage = self.encode_modalities(features, labels=labels, apply_text_dropout=False)
    return self.classify_from_gated(
        stage["gated"],
        projected_raw=stage["projected_raw"],
        projected_pre_gate=stage["projected_pre_gate"],
        return_attention=return_attention,
        return_hidden=return_hidden,
        labels=labels,
    )

