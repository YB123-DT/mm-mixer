# Source: vendor/iemocap/base/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/iemocap/base/multiattn.py:686
def __init__(
    self,
    embed_dims,
    num_classes,
    modalities=["v", "a", "t"],
    fusion_dim=256,
    num_transformer_layers=1,
    num_heads=4,
    dropout=0.15,
    modality_importance=None,
    use_moe=True,
    use_contrastive=True,
    aux_from_raw_projected=False,
    aux_before_feature_selection=False,
    align_self_weight=0.7,
    use_dialogue_graph=False,
    dialogue_graph_modalities=None,
    dialogue_graph_window=8,
    dialogue_graph_layers=2,
    dialogue_graph_dropout=0.1,
    dialogue_graph_num_speakers=2,
):
    super().__init__()
    self.modalities = modalities
    self.fusion_dim = fusion_dim
    self.use_moe = use_moe
    self.use_contrastive = use_contrastive
    self.aux_from_raw_projected = aux_from_raw_projected
    self.aux_before_feature_selection = aux_before_feature_selection
    self.align_self_weight = align_self_weight
    self.use_dialogue_graph = use_dialogue_graph
    self.dialogue_graph_modalities = set(dialogue_graph_modalities or [])

    if modality_importance is None:
        modality_importance = {"t": 0.65, "a": 0.2, "v": 0.15}
    self.modality_importance = {k: v for k, v in modality_importance.items() if k in modalities}
    if self.modality_importance:
        total_weight = sum(self.modality_importance.values())
        self.modality_importance = {k: v / total_weight for k, v in self.modality_importance.items()}

    if use_moe:
        self.proj = nn.ModuleDict(
            {
                m: MixtureOfExperts(embed_dims[m], fusion_dim, num_experts=4, top_k=2)
                for m in modalities
            }
        )
    else:
        self.proj = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.Linear(embed_dims[m], fusion_dim),
                    nn.LayerNorm(fusion_dim, eps=1e-5),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for m in modalities
            }
        )
    self.seq_proj = nn.ModuleDict(
        {
            m: nn.Sequential(
                nn.Linear(embed_dims[m], fusion_dim),
                nn.LayerNorm(fusion_dim, eps=1e-5),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for m in modalities
        }
    )

    if len(modalities) > 1:
        self.feature_aligners = nn.ModuleDict(
            {
                f"{m1}_{m2}": FeatureAlignmentModule(fusion_dim)
                for i, m1 in enumerate(modalities)
                for m2 in modalities[i + 1 :]
            }
        )

    self.adaptive_fusion = AdaptiveFusionGate(fusion_dim, len(modalities))
    self.feature_selectors = nn.ModuleDict({m: FeatureGatingModule(fusion_dim) for m in modalities})

    self.quality_detector = nn.ModuleDict(
        {
            m: nn.Sequential(
                nn.Linear(embed_dims[m], 128),
                nn.LayerNorm(128, eps=1e-5),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
            for m in modalities
        }
    )

    self.info_gates = nn.ModuleDict({m: InformationGateModule(fusion_dim) for m in modalities})

    self.gates = nn.ModuleDict(
        {
            m: nn.Sequential(
                nn.Linear(fusion_dim * 2, fusion_dim),
                nn.LayerNorm(fusion_dim, eps=1e-5),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, fusion_dim),
                nn.Sigmoid(),
            )
            for m in modalities
        }
    )

    if len(modalities) > 1:
        self.cross_attn = nn.ModuleDict(
            {
                q: nn.MultiheadAttention(
                    embed_dim=fusion_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for q in modalities
            }
        )
    else:
        self.cross_attn = None

    if use_contrastive:
        self.contrastive = ContrastiveLearningModule(fusion_dim)

    enc_layer = nn.TransformerEncoderLayer(
        d_model=fusion_dim,
        nhead=num_heads,
        dim_feedforward=fusion_dim * 4,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_transformer_layers)
    self.pool_queries = nn.Parameter(torch.randn(1, 3, fusion_dim))
    self.pool = nn.MultiheadAttention(fusion_dim, num_heads, dropout=dropout, batch_first=True)
    self.feature_integrator = nn.Sequential(
        nn.Linear(fusion_dim * 3, fusion_dim * 2),
        nn.LayerNorm(fusion_dim * 2, eps=1e-5),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(fusion_dim * 2, fusion_dim),
        nn.LayerNorm(fusion_dim, eps=1e-5),
        nn.Dropout(dropout * 0.5),
    )
    self.num_classifier_heads = 3
    self.classifiers = nn.ModuleList([nn.Linear(fusion_dim, num_classes) for _ in range(self.num_classifier_heads)])
    self.mod_classifiers = nn.ModuleDict(
        {
            m: nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(fusion_dim // 2, num_classes),
            )
            for m in modalities
        }
    )
    self.confidence_estimator = nn.Sequential(
        nn.Linear(fusion_dim, 64),
        nn.GELU(),
        nn.Linear(64, 1),
        nn.Sigmoid(),
    )
    self.uncertainty_estimator = nn.Sequential(
        nn.Linear(fusion_dim, 64),
        nn.GELU(),
        nn.Linear(64, 1),
        nn.Softplus(),
    )
    if self.use_dialogue_graph:
        self.dialogue_refiners = nn.ModuleDict(
            {
                m: DialogueGraphRefiner(
                    dim=fusion_dim,
                    num_speakers=dialogue_graph_num_speakers,
                    window=dialogue_graph_window,
                    layers=dialogue_graph_layers,
                    dropout=dialogue_graph_dropout,
                )
                for m in self.dialogue_graph_modalities
                if m in modalities
            }
        )
        self.dialogue_graph_blend = nn.ParameterDict(
            {
                m: nn.Parameter(torch.tensor(0.5))
                for m in self.dialogue_refiners.keys()
            }
        )

