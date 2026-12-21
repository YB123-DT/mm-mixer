# P-Accept Evaluation Report: Beyond the Ground Truth: Distilling Context-Dependent Competing Emotions in Multimodal Conversations

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.140` · Peer sources Local PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{74.5\%}$ *(90% CI: [52.6%, 89.5%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{58.4\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers. *(Probability clears a higher tier, capped at Accept because Stage A flagged a major flaw with a weak or no champion case.)*

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **74.5%** *(90% CI: 52.6%–89.5%)* | **2.98×** the EMNLP base rate (25.0%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **58.4%** *(90% CI: 43.9%–71.9%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+2.17` log-odds lift) | Cutoffs at EMNLP: Rej `<11.6%` · B-Rej `<28.0%` · B-Acc `<54.5%` · Acc `<73.2%` · Strong `≥73.2%` & Stage 2 `>50%` |
| **Target Venue** | **EMNLP** ($\pi_v = 25.0\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.3-astra` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `90.9%` · Direct Pairwise `27.0%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted EMNLP Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Overall** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+3.512`
- **Cohort-Anchored Relative Score Z-Score:** `+0.96` (candidate `7.03` vs. ref mean `5.44`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2 / 3 wins** (`67%`, mean dominance margin `+0.83` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `2026.emnlp-main.962` | **LOSS** | `-1.5` | Paper_B delivers a more consequential intervention with substantial, reproducible improvements across heterogeneous tasks and model backbones, including an 8.5-point SHARDED advantage over RLSTA on the primary model. Paper_A offers an insightful diagnostic contribution, but its strongest evidence establishes contextual teacher imitation more convincingly than independently validated improvements in emotion recognition. |
| `2026.emnlp-main.2105` | **WIN** | `+2.0` | Paper_A contributes a more distinctive diagnostic with a mathematically defensible cancellation property and carefully controlled evidence supporting its central claim. Paper_B tackles a consequential problem and reports promising gains, but its central mechanistic novelty and causal interpretation are substantially less established relative to acknowledged prior methods. |
| `2026.emnlp-main.1917` | **WIN** | `+2.0` | Paper_A provides a more distinctive and carefully validated scientific contribution through its diagnostic design, with conclusions appropriately bounded by its negative and inconclusive controls. Paper_B demonstrates meaningful practical gains, but its central algorithmic novelty and causal explanation remain substantially less established because the experimental design confounds several major changes. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** A reviewer interested in distillation diagnostics could defend acceptance on the strength of the paired exchange design and unusually careful control experiments. The derivative model and unresolved gap between teacher fidelity and independently validated emotional understanding make a strong champion or Best Paper case difficult.
- **Veto Risk / Fatal Flaw Audit (`major`):** The strongest positive evidence measures fidelity to the teacher pool used for distillation, while independent human-agreement interactions and confusion-preserving performance controls remain statistically inconclusive. This limits the central diagnostic's demonstrated semantic impact, especially given the incremental architecture.

### Where Your Draft Beats Accepted Peers
- The bidirectional exchange statistic has a precise cancellation guarantee for judges using only the shared label and isolated competitor, and Figure 4 demonstrates consistent history interactions across three datasets.
- The fixed-entropy and matched-shuffling controls expose how strongly the estimated value of competitor identity depends on the comparison distribution, reducing the IEMOCAP advantage from 2.53 to 0.61 pp.
- Figure 3 evaluates 1,121 human-annotated turns and retains a 7.62 pp history benefit on 564 turns with correct primary predictions under both conditions, with a 95% interval of [2.86, 12.59].
- Table 5 reports an attractive downstream deployment profile of 2.61M parameters, 22.22 MFLOPs and 0.824 ms per valid turn, alongside competitive primary-label performance.

### Highest-Leverage Gaps & Revision Priorities
1. Teacher-defined evaluation favors the distilled student's training objective. Direct secondary-annotation gains are only 0.62 and 0.70 pp, and neither human-agreement history interaction excludes zero.
2. The architecture and learning objective largely repackage established components. Table 4 shows relatively small modality- and channel-mixing contributions, leaving limited independent architectural novelty.
3. The strongest confusion-preserving competitor controls have confidence intervals spanning zero on both evaluated datasets, and the single-competitor intervention cannot attribute the full-distribution distillation gain to contextual evidence.
4. Generalization evidence is restricted by one IEMOCAP test session, three student seeds sharing a teacher pool, fixed intervention draws and checkpoint-conditional uncertainty estimates. The supplied evaluation also leaves pair coverage and sensitivity to the 0.05 matching threshold unclear.

### Blind Comparative Standing Notes
1. The distinctive exchange diagnostic and unusually rigorous intervention controls establish meaningful teacher-transfer findings, although inconclusive independent human validation limits their broader impact.
2. The original paired exchange diagnostic and unusually rigorous counterfactual controls establish meaningful scientific value despite inconclusive independent evidence that transferred teacher preferences improve emotional understanding.
3. The mathematically grounded exchange diagnostic and unusually discriminating controls earn a high ranking despite inconclusive evidence that teacher-specific knowledge improves human-aligned emotional understanding.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | CALM: Class-Conditional Sparse Attention Vectors for Large Audio-Language Models | — | `#8.0` | 12 | `0.123` | Local PDF |
| 2 | UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling | — | `#7.3` | 14 | `0.147` | Local PDF |
| 3 | EmoLASP: Emotion Recognition with Language Models and Answer Set Programming | — | `#10.7` | 13 | `0.179` | Local PDF |
| 4 | X3-OPD: Distilling Reasoning into Large Audio-Language Models via On-Policy Alignment | — | `#8.0` | 14 | `0.132` | Local PDF |
| 5 | Counteraction-Aware Multi-Teacher On-Policy Distillation for General Capability Recovery with Domain Preservation | — | `#5.3` | 17 | `0.094` | Local PDF |
| 6 | OSPD: On-Policy Self-Distillation for Persona-Consistent Dialogue | — | `#6.3` | 22 | `0.161` | Local PDF |
| 7 | HyDRA: Hyperbolic Damage-aware Recovery and Adaptation for Robust Multimodal Sentiment Analysis with Incomplete Data | — | `#4.0` | 29 | `0.119` | Local PDF |
| 8 | Emotion Experience, Expression, and Perception: Emotion Analysis on Multimodal Social Media Posts | — | `#1.0` | 28 | `0.130` | Local PDF |
| 9 | Evaluating LLM-generated Explanatory Dialogue Turns through Dialogue Completion | — | `#10.3` | 31 | `0.144` | Local PDF |
| 10 | MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation | — | `#2.0` | 21 | `0.166` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
