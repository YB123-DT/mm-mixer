# Literature boundaries for the joint interaction hypothesis

Targeted search across multimodal language, ERC, video, forecasting and efficient attention. These precedents limit novelty claims. This is not an exhaustive priority review.

| Work | Prior mechanism | Consequence for this experiment |
|---|---|---|
| [MulT, ACL 2019](https://aclanthology.org/P19-1656/) | Directional cross-modal attention across distinct times | Direct historical audio to text retrieval alone is established. |
| [MMGCN, ACL 2021](https://aclanthology.org/2021.acl-long.440/) | Modality graphs and inter-modality links in ERC | Compare direct and multi-hop access explicitly. J2 permits indirect access. |
| [TimeSformer, ICML 2021](https://proceedings.mlr.press/v139/bertasius21a.html) | Joint and divided space-time attention compared empirically, with divided attention strong on video | Dense connectivity need not improve accuracy. Video results cannot determine MERC performance. |
| [TimeFilter, ICML 2025](https://proceedings.mlr.press/v267/hu25ac.html) | Patch-specific selection of spatial and temporal graph dependencies | Selecting relation types dynamically is already explored. J1/J2 use fixed masks. |
| [Higher Order Transformers](https://arxiv.org/abs/2412.02919) | Kronecker factorization for multi-axis attention | A generic sum of separable operators needs a sharper contribution. |
| [Scatterbrain](https://arxiv.org/abs/2110.15343) | Sparse plus low-rank attention approximation | A residual correction is an established approximation strategy. |

J1 minus J2 is an edge-availability contrast. It cannot measure approximation error of O2. Estimating such error requires a common target, e.g. fitting a separable approximation to the same frozen joint operator on training dialogues, then testing whether restoring its omitted component corrects decisions on held-out dialogues. J1 has no privileged status as an ideal operator.
