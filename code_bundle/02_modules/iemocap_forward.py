# Source: vendor/iemocap/base/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/iemocap/base/multiattn.py:912
def forward(self, features, return_attention=False, labels=None):
    projected = {}
    projected_pre_selection = {}
    quality_scores = {}

    for m in self.modalities:
        if m in features:
            projected[m] = self.proj[m](features[m])
            if self.aux_before_feature_selection:
                projected_pre_selection[m] = projected[m].clone()
            projected[m] = self.feature_selectors[m](projected[m])
            quality_scores[m] = self.assess_modality_quality(features[m], m)
        else:
            projected[m] = torch.zeros(
                features[list(features.keys())[0]].size(0),
                self.fusion_dim,
                device=features[list(features.keys())[0]].device,
            )
            quality_scores[m] = torch.tensor(0.1, device=projected[m].device)

    # Save pre-Sinkhorn features for clean aux logits
    projected_raw = None
    if self.aux_from_raw_projected:
        projected_raw = {m: projected[m].clone() for m in self.modalities}

    if self.use_dialogue_graph:
        speaker_ids = features.get("graph_speaker_ids")
        graph_mask = features.get("graph_mask")
        target_idx = features.get("graph_target_idx")
        if speaker_ids is not None and graph_mask is not None and target_idx is not None:
            for m, refiner in self.dialogue_refiners.items():
                seq_key = f"graph_seq_{m}"
                if seq_key not in features:
                    continue
                seq_projected = self.seq_proj[m](features[seq_key])
                refined = refiner(
                    seq_projected,
                    speaker_ids=speaker_ids,
                    mask=graph_mask.bool(),
                    target_idx=target_idx,
                )
                blend = torch.sigmoid(self.dialogue_graph_blend[m])
                projected[m] = projected[m] * (1.0 - blend) + refined * blend
                if projected_raw is not None:
                    projected_raw[m] = projected[m].clone()

    if len(self.modalities) > 1 and hasattr(self, "feature_aligners"):
        aligned_features = {}
        for i, m1 in enumerate(self.modalities):
            aligned_features[m1] = projected[m1]
            for m2 in self.modalities[i + 1 :]:
                key = f"{m1}_{m2}"
                if key in self.feature_aligners:
                    aligned, _ = self.feature_aligners[key](projected[m1], projected[m2])
                    aligned_features[m1] = aligned_features[m1] * self.align_self_weight + aligned * (1.0 - self.align_self_weight)
        projected = aligned_features

    modality_list = [projected[m] for m in self.modalities]
    fused_context, fusion_weights = self.adaptive_fusion(modality_list)

    for m in self.modalities:
        projected[m] = self.info_gates[m](projected[m], fused_context)

    gated = {}
    for m in self.modalities:
        combined = torch.cat([projected[m], fused_context], dim=-1)
        if isinstance(self.gates[m], nn.Sequential) and isinstance(self.gates[m][0], nn.Identity):
            gated[m] = projected[m]
        else:
            gate = self.gates[m](combined)
            gated[m] = projected[m] * gate + projected[m] * 0.1

    cross_out = []
    attentions = {}

    if len(self.modalities) > 1 and self.cross_attn is not None:
        for q_mod in self.modalities:
            others = []
            for m in self.modalities:
                if m != q_mod:
                    if len(gated[m].shape) == 3:
                        feat = gated[m].mean(dim=1)
                    else:
                        feat = gated[m]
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
    confidence = self.confidence_estimator(features_fused)
    uncertainty = self.uncertainty_estimator(features_fused)

    all_logits = []
    for classifier in self.classifiers:
        all_logits.append(classifier(features_fused))
    logits = torch.stack(all_logits).mean(dim=0)

    aux_logits = {}
    aux_source = (
        projected_pre_selection
        if self.aux_before_feature_selection
        else projected_raw if projected_raw is not None else gated
    )
    for m in self.modalities:
        if len(aux_source[m].shape) == 3:
            mod_feat = aux_source[m].mean(dim=1)
        else:
            mod_feat = aux_source[m]
        aux_logits[m] = self.mod_classifiers[m](mod_feat)

    contrastive_loss = None
    if self.training and self.use_contrastive and labels is not None:
        contrastive_loss = self.contrastive(features_fused, labels)

    if return_attention:
        returned_aux = None if getattr(self, "disable_aux_loss", False) and self.training and labels is not None else aux_logits
        return logits, returned_aux, attentions, pool_weights, confidence, uncertainty, contrastive_loss

    if contrastive_loss is not None:
        returned_aux = None if getattr(self, "disable_aux_loss", False) and self.training and labels is not None else aux_logits
        return logits, returned_aux, contrastive_loss

    returned_aux = None if getattr(self, "disable_aux_loss", False) and self.training and labels is not None else aux_logits
    return logits, returned_aux

