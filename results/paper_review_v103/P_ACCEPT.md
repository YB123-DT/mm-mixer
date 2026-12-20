# P-Accept Evaluation Report: Beyond the Ground Truth: Distilling Context-Dependent Competing Emotions in Multimodal Conversations

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.137` · Peer sources Local PDF 10

## Executive Verdict & Positioning

### Positioning: **Strong Accept**  |  $P(\text{Accept}) = \mathbf{82.4\%}$ *(90% CI: [62.0%, 93.8%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{64.8\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **82.4%** *(90% CI: 62.0%–93.8%)* | **3.29×** the EMNLP base rate (25.0%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **64.8%** *(90% CI: 49.8%–77.5%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+2.64` log-odds lift) | Cutoffs at EMNLP: Rej `<11.6%` · B-Rej `<28.0%` · B-Acc `<54.5%` · Acc `<73.2%` · Strong `≥73.2%` & Stage 2 `>50%` |
| **Target Venue** | **EMNLP** ($\pi_v = 25.0\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.2-sol` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `94.4%` · Direct Pairwise `36.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted EMNLP Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Overall** | **86.7%** | `██████████░░` | 2.33 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+3.904`
- **Cohort-Anchored Relative Score Z-Score:** `+1.27` (candidate `7.23` vs. ref mean `5.36`)
- **Permutation Stability ($\sigma_{perm}$):** `0.058`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2W-1T-0L** (`83%`, mean dominance margin `+1.00` on $[-3, +3]$) · A/B+B/A swap-consistent `67%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `2026.emnlp-main.306` | **TIE (order-flip)** | `+0.0` | Paper A narrowly prevails because its transferable diagnostic, carefully constructed controls, and replicated context-dependent effects provide greater methodological depth and stronger evidence for its principal scientific claim. Paper B offers a potentially enduring research resource, but its central explanatory findings remain more vulnerable to confounding and alternative interpretations. |
| `2026.emnlp-main.10` | **WIN** | `+1.5` | Paper_A offers greater scientific novelty through a controlled evaluation methodology that challenges existing assumptions about what knowledge distillation transfers, with complementary human validation and carefully designed counterfactual experiments. Paper_B provides broader practical improvements, but its incremental algorithmic contribution and weaknesses in reliability estimation and evaluation make it less compelling at an elite conference. |
| `2026.emnlp-main.1917` | **WIN** | `+1.5` | Paper_A offers a more distinctive scientific contribution through a carefully controlled diagnostic that reveals what contextual distillation actually transfers and how weaker controls inflate its apparent benefits. Paper_B addresses a broader problem with promising empirical results, but its incremental algorithmic novelty and insufficient isolation of the central technical contribution make it less compelling for elite-conference acceptance. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A senior PC member could reasonably support acceptance based on the paired exchange diagnostic, its consistent three-dataset results, and the unusually careful confusion-preserving controls. Limited architectural novelty, modest performance gains, and incomplete independent validation prevent a strong champion or Best Paper case.
- **Veto Risk / Fatal Flaw Audit (`major`):** The biggest potential PC veto is the limited generality and human validity of the central diagnostic: students are evaluated primarily against the same teacher ensemble that supplied their training targets, using a single incremental architecture and history-removal interventions susceptible to distribution shift. The evidence establishes teacher-aligned context dependence more convincingly than the acquisition of genuinely appropriate competing emotions.

### Where Your Draft Beats Accepted Peers
- Equation 14 and Figure 1 introduce an interpretable exchange diagnostic whose symmetric scoring exactly cancels preferences based exclusively on the shared annotated label and isolated leading competitor.
- Figure 4 demonstrates consistent positive distillation-by-history interactions of 2.34, 4.72, and 2.70 pp across three datasets, with all reported dialogue-bootstrap confidence intervals excluding zero.
- Figure 3 provides independent human-annotation evidence on 1,121 IEMOCAP turns, including a 7.62 pp history benefit among 564 turns for which primary predictions remain correct under both conditions.
- Table 6 and the subsequent matched-shuffling experiment expose how an apparently substantial 2.53 pp distillation benefit can shrink to 0.61 pp after controlling for common class confusions.

### Highest-Leverage Gaps & Revision Priorities
1. The student transfer diagnostic primarily measures agreement with its own training teachers. Human-annotation validation is restricted to selected teacher predictions, leaving the student's acquisition of human-supported competing emotions insufficiently established.
2. History removal is a potentially out-of-distribution intervention for both judges. The experiment lacks corresponding models trained without history and independent architectural replications of the diagnostic.
3. Statistical robustness is limited by one IEMOCAP test session, three student seeds sharing a teacher pool, fixed history interventions, and confidence intervals conditional on selected checkpoints. The dependence created by repeatedly pairing utterances across dialogues requires clearer treatment.
4. MM-Mixer is architecturally derivative, with Table 4 attributing most structural gains to established dialogue attention. MELD improvements are small, and M3ED improvements over ConFilMER are statistically insignificant despite complete failure on fear recognition.

### Blind Comparative Standing Notes
1. The original paired exchange diagnostic, rigorous confusion-preserving controls, and consistent cross-dataset findings establish meaningful scientific insight despite teacher-dependent validation and derivative architecture.
2. An original paired-exchange diagnostic and unusually rigorous confusion-preserving controls deliver substantial scientific insight, although teacher-relative validation limits broader conclusions.
3. The original paired exchange diagnostic and unusually careful confusion-preserving controls provide credible scientific insight, although teacher-dependent validation limits its broader significance.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | CALM: Class-Conditional Sparse Attention Vectors for Large Audio-Language Models | — | `#5.7` | 12 | `0.123` | Local PDF |
| 2 | UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling | — | `#8.0` | 14 | `0.144` | Local PDF |
| 3 | EmoLASP: Emotion Recognition with Language Models and Answer Set Programming | — | `#11.0` | 13 | `0.180` | Local PDF |
| 4 | X3-OPD: Distilling Reasoning into Large Audio-Language Models via On-Policy Alignment | — | `#9.3` | 14 | `0.125` | Local PDF |
| 5 | Counteraction-Aware Multi-Teacher On-Policy Distillation for General Capability Recovery with Domain Preservation | — | `#5.3` | 17 | `0.084` | Local PDF |
| 6 | OSPD: On-Policy Self-Distillation for Persona-Consistent Dialogue | — | `#7.0` | 22 | `0.155` | Local PDF |
| 7 | HyDRA: Hyperbolic Damage-aware Recovery and Adaptation for Robust Multimodal Sentiment Analysis with Incomplete Data | — | `#4.0` | 29 | `0.117` | Local PDF |
| 8 | Emotion Experience, Expression, and Perception: Emotion Analysis on Multimodal Social Media Posts | — | `#2.3` | 28 | `0.129` | Local PDF |
| 9 | Evaluating LLM-generated Explanatory Dialogue Turns through Dialogue Completion | — | `#9.7` | 31 | `0.144` | Local PDF |
| 10 | MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation | — | `#1.3` | 21 | `0.168` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
