# Should different evidence sources retrieve the same dialogue turns?

The aim is higher conversational emotion recognition accuracy. This is a model proposal, with no new classification scores or claim of priority. The targeted search below covers adjacent operators and experimental designs.

## Evidence and scope

SimBaMM already compares 19 methods on nine datasets. CubeMLP uses three axes, MulT uses directional attention across time, TiVaT jointly models time and variables, and MMDAG restricts cross-turn connections to the same modality. See the linked papers below.

- [Diagonal vs full mixing](../../results/dialogue_css_m_axis_controls_20261211/README.md) adds 0.711 and 0.029 peak WF1 points on IEMOCAP and MELD. The mean of each seed's last ten scores changes by +1.797 and −0.040. This is [O0](../../results/dialogue_css_block_order_20261211/README.md), so it cannot establish an O2 effect.
- [First-layer V replacement](../../results/o2_axes/DIAGNOSTICS.md) with pre-M features costs 1.505 and 0.432 points in frozen O2. Replacing K changes WF1 by −0.154 and +0.009. [Retraining without the first M](../../results/o2_stages_20261212/README.md) costs 0.799 points on IEMOCAP across three seeds, with a changed dropout stream. Historical test-selected peaks are exploratory.

## First candidate

Within a target slot, head and speaker relation, the source information already written into that slot shares a temporal distribution. Different heads and later layers might already compensate. For example, a reply may refer to the latest question while the relevant vocal emphasis occurred earlier.

Modify layer one only. For query i, target m and source n, take existing causal weights a. Restrict J to strictly earlier turns of the given speaker relation where both slots exist. Reuse target Q with source-slot K and the original distance bias to form b by softmax over J. Let p be the sum of a over J. Project pre-M source features with the existing temporal V projection to obtain v. Add to each head

    sum_{n != m} g[m,n] * sum_{j in J} (p * b[j] - a[j]) * v[j,n]

Use six zero-initialized coefficients shared across relations and heads. Compute differences before dropout. Return zero with fewer than two eligible turns. Keep M, the self term, the speaker gate, layer two, classifier and CE. Only the added coefficients sum to zero. Output norms can change. This does not exactly decompose mixed features after LayerNorm. Extra QK products cost compute.

[Joint mixing](../../results/o2_axes/README.md) mixes values before temporal weighting. [Lag36](../../results/o2_lag36/README.md) uses three fixed lags. [N5](../../results/dialogue_css_mechanisms_20261210/README.md) merges other-speaker evidence and changes the intra mask. The candidate tests source-specific temporal redistribution. Differential attention already exists.

First measure training coverage of J, p and divergence by edge. Compare O2, source K and uniform b with identical source V across three seeds. Verify initialization, causality, missing masks and zero correction for constant values. Track paired WF1, latency and history strata. Use training-dialogue validation or a fixed budget across conditions. Stop unless both controls are consistently beaten. Historical test reuse requires independent confirmation.

## Lower priority

The [CPU probe](probe.py) uses training inputs only, retaining the merged MELD training split. Predict current audio using the closest raw CSS text cosine match among at least two valid earlier same-speaker turns. Normalize pooled MSE by the earlier same-speaker mean predictor. Resample dialogues 2,000 times with seed 42. [Results](probe.json)

|Dataset|Eligible|Latest|Nearest|75% mean + 25% nearest|95% interval for change vs mean|
|---|---:|---:|---:|---:|---:|
|IEMOCAP|5330/5810|1.612|1.545|0.9978|−0.63% to +0.17%|
|MELD|5693/11098|1.104|1.334|0.9956|−0.85% to −0.06%|

Raw audio scales affect MSE. Text cosine is a proxy. The probe cannot predict emotion scores or rule out learned memory.

## Screening notes

- [Fusion or Confusion? Multimodal Complexity Is Not All You Need](https://arxiv.org/abs/2512.22991) (arXiv 2025) — A controlled comparison of 19 methods on nine datasets. Table 1 includes neither IEMOCAP nor MELD.

- [Does my multimodal model learn cross-modal interactions? It’s harder to tell than you might think!](https://aclanthology.org/2020.emnlp-main.62/) (EMNLP 2020) — EMAP removes nonadditive interactions from a trained predictor across seven image–text tasks.

- [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053) (TMLR 2023) — Cross-variate benefits vary by task. The M5 experiment also uses auxiliary features, limiting attribution.

- [MetaFormer Is Actually What You Need for Vision](https://openaccess.thecvf.com/content/CVPR2022/papers/Yu_MetaFormer_Is_Actually_What_You_Need_for_Vision_CVPR_2022_paper.pdf) (CVPR 2022) — Identity, frozen random, pooling and depthwise mixing isolate the role of the operator within one backbone.

- [Are Language Models Actually Useful for Time Series Forecasting?](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html) (NeurIPS 2024) — Removes or replaces the language model in three forecasting architectures to test generality.

- [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html) (ICML 2019) — Collapsing linear layers yields fixed low-pass filtering and classification. Nonlinear O2 does not inherit this equivalence.

- [How Much Does Attention Actually Attend? Questioning the Importance of Attention in Pretrained Transformers](https://aclanthology.org/2022.findings-emnlp.101/) (Findings of EMNLP 2022) — PAPA replaces dynamic attention with averages. A dialogue adaptation must respect speaker, length and causal masks.

- [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504) (AAAI 2023) — Table 5 shuffles sequences to test temporal sensitivity. Preserve targets, history boundaries and valid lengths in dialogue.

- [Exploring the Role of Context in Utterance-level Emotion, Act and Intent Classification in Conversations: An Empirical Study](https://aclanthology.org/2021.findings-acl.124/) (Findings of ACL-IJCNLP 2021) — Prior dialogue work examines order and speaker dependencies. Shuffling alone adds little novelty.

- [CubeMLP: An MLP-based Model for Multimodal Sentiment Analysis and Depression Estimation](https://arxiv.org/abs/2207.14087) (ACM MM 2022) — Sequence, modality and channel mixing have precedent. Establish what changes under causal speaker-conditioned history.

- [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210) (ICLR 2025) — Multiple predictions share parameters. Compare quality and cost jointly, accounting for sequential execution in O2.

- [Multimodal Transformer for Unaligned Multimodal Language Sequences](https://aclanthology.org/P19-1656/) (ACL 2019) — Directional crossmodal attention across time already exists.

- [MMDAG: Multimodal Directed Acyclic Graph Network for Emotion Recognition in Conversation](https://aclanthology.org/2022.lrec-1.733/) (LREC 2022) — Cross-turn edges are unimodal. Within each turn audio and vision can feed text.

- [TiVaT: A Transformer with a Single Unified Mechanism for Capturing Asynchronous Dependencies in Multivariate Time Series Forecasting](https://arxiv.org/abs/2410.01531) (arXiv 2024) — Joint time and variate attention has precedent.

- [Relational graph-driven differential denoising and diffusion attention fusion for multimodal conversation emotion recognition](https://arxiv.org/abs/2603.25752) (arXiv 2026) — Preprint modeling speaker-dependent intra- and cross-modal relations.

- [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html) (ICML 2021) — Online key-value correction motivates testing whether the memory can predict new observations.

- [ICON: Interactive Conversational Memory Network for Multimodal Emotion Detection](https://aclanthology.org/D18-1280/) (EMNLP 2018) — Speaker memory and interaction have precedent.

- [Multimodal Contrastive Learning via Uni-Modal Coding and Cross-Modal Prediction for Multimodal Sentiment Analysis](https://arxiv.org/abs/2210.14556) (arXiv 2022) — Cross-modal prediction has already been used in sentiment learning.

- [Differential Transformer](https://arxiv.org/abs/2410.05258) (arXiv 2024) — Subtracting attention maps has precedent.
