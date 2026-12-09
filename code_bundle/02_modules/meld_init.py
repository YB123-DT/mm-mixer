# Source: vendor/meld/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

# vendor/meld/multiattn.py:1887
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
    fusion_dropout=0.0,
    load_balance_lambda=0.0,
    use_aitm=False,
    use_ple=False,
    fusion_mode="hierarchical",  # "hierarchical" or "concat"
    **kwargs,
):
    super().__init__()
    self.modalities = modalities
    self.fusion_dim = fusion_dim
    self.use_moe = use_moe
    self.use_contrastive = use_contrastive
    self.load_balance_lambda = load_balance_lambda
    self.use_aitm = use_aitm
    self.use_ple = use_ple
    self.fusion_mode = fusion_mode
    self.text_dropout = kwargs.get("text_dropout", 0.0)
    self.aux_from_projected = kwargs.get("aux_from_projected", False)
    self.aux_from_raw_projected = kwargs.get("aux_from_raw_projected", False)
    self.merge_info_gate = kwargs.get("merge_info_gate", False)
    self.align_self_weight = kwargs.get("align_self_weight", 0.7)
    self.use_tguided_router_fusion = kwargs.get("use_tguided_router_fusion", False)
    self.router_use_preserve_branch = kwargs.get("router_use_preserve_branch", True)
    self.router_use_cross_branch = kwargs.get("router_use_cross_branch", True)
    self.router_use_learned_mixer = kwargs.get("router_use_learned_mixer", True)
    self.router_use_context_router = kwargs.get("router_use_context_router", True)
    # Strict layerwise controls deliberately reuse the original three
    # classifier modules.  These flags add no module/parameter and consume
    # no RNG, which keeps A0 bit-identical to Clean at initialization.
    self.layerwise_variant = kwargs.get("layerwise_variant")
    if self.layerwise_variant is not None:
        from layerwise_objectives import resolve_layerwise_variant

        self.layerwise_spec = resolve_layerwise_variant(self.layerwise_variant)
        self.layerwise_variant = self.layerwise_spec.name
    else:
        self.layerwise_spec = None
    self.layerwise_alpha = float(kwargs.get("layerwise_alpha", 0.3))
    self.layerwise_gamma = float(kwargs.get("layerwise_gamma", 0.1))
    self.layerwise_margin = float(kwargs.get("layerwise_margin", 0.0))
    self.layerwise_tau = float(kwargs.get("layerwise_tau", 0.1))
    self._head_logits = None
    self._layerwise_taps = None
    self._fusion_weights = None  # stored for loss / diagnostics
    self._context_weights = None
    self.capacity_variant = kwargs.get("capacity_variant")
    self.information_gate_enabled = bool(kwargs.get("information_gate_enabled", True))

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

    if len(modalities) > 1:
        self.feature_aligners = nn.ModuleDict(
            {
                f"{m1}_{m2}": FeatureAlignmentModule(fusion_dim)
                for i, m1 in enumerate(modalities)
                for m2 in modalities[i + 1 :]
            }
        )

    if self.use_tguided_router_fusion:
        self.router_fusion_block = TGuidedRouterFusionBlock(
            fusion_dim=fusion_dim,
            modalities=modalities,
            dropout=dropout,
            residual_scale=kwargs.get("router_residual_scale", 0.08),
            route_temperature=kwargs.get("router_temperature", 1.0),
            preserve_logit_bias=kwargs.get("router_preserve_bias", 0.75),
            use_preserve_branch=self.router_use_preserve_branch,
            use_cross_branch=self.router_use_cross_branch,
            use_router_mixer=self.router_use_learned_mixer,
            use_context_router=self.router_use_context_router,
        )
        self.adaptive_fusion = None
    elif use_ple:
        self.adaptive_fusion = PLEFusionGate(fusion_dim, len(modalities))
    else:
        self.adaptive_fusion = AdaptiveFusionGate(fusion_dim, len(modalities), fusion_dropout)

    # Concat fusion: simple MLP over concatenated projected features
    if fusion_mode == "concat":
        concat_dim = fusion_dim * len(modalities)
        self.concat_fusion = nn.Sequential(
            nn.Linear(concat_dim, fusion_dim * 2),
            nn.LayerNorm(fusion_dim * 2, eps=1e-5),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim, eps=1e-5),
            nn.GELU(),
        )

    # Logit-gate fusion: T predicts base, gate controls A/V correction
    if fusion_mode == "logit_gate":
        self.logit_gate_net = nn.Sequential(
            nn.Linear(fusion_dim * len(modalities), fusion_dim),
            nn.LayerNorm(fusion_dim, eps=1e-5),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, len(modalities) - 1),  # one gate per non-T modality
            nn.Sigmoid(),
        )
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

    if self.use_tguided_router_fusion:
        self.info_gates = None
        self.gates = nn.ModuleDict()
    elif self.merge_info_gate:
        # Merged: single-step modality refinement (replaces InfoGate + FeatureGating)
        self.info_gates = None
        self.gates = nn.ModuleDict(
            {
                m: UnifiedModalityGate(fusion_dim, dropout)
                for m in modalities
            }
        )
    else:
        self.info_gates = nn.ModuleDict({m: InformationGateModule(fusion_dim) for m in modalities})
        if use_aitm:
            gate_dims = {m: fusion_dim * 3 if m in ('a', 'v') else fusion_dim * 2 for m in modalities}
        else:
            gate_dims = {m: fusion_dim * 2 for m in modalities}
        self.gates = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.Linear(gate_dims[m], fusion_dim),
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

    if self.capacity_variant == "S15M":
        self.transformer_encoder = SubspaceTokenEncoder(
            token_count=6,
            token_dim=256,
            ffn_dim=1024,
            layers=2,
            dropout=dropout,
            heads=num_heads,
        )
        if fusion_dim != 256:
            raise ValueError("S15M requires fusion_dim=256")
        if self.information_gate_enabled:
            raise ValueError("S15M requires InformationGate OFF")
        self.info_gates = nn.ModuleDict(
            {m: IdentityInformationGate() for m in self.modalities}
        )
    else:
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
    self.use_class_conditional = kwargs.get("use_class_conditional", False)
    if self.use_class_conditional:
        self.class_modality_bias = nn.Parameter(torch.zeros(num_classes, len(modalities)))
        self.class_predictor = nn.Sequential(
            nn.Linear(fusion_dim * len(modalities), fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, num_classes),
        )

