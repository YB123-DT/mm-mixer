# P-Accept Evaluation Report: Beyond the Ground Truth: Distilling Context-Dependent Competing Emotions in Multimodal Conversations

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.089` · Peer sources Local PDF 10

> **[!] SANITY CHECK (WARN):** Borderline peer alignment (Award / Oral vs. Poster/Main): 46.9% concordance (15/32 pairs, Somers' D=-0.06, perm p=0.611); could reflect subfield review noise or weak model discrimination.

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{60.8\%}$ *(90% CI: [38.9%, 82.4%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{49.0\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **60.8%** *(90% CI: 38.9%–82.4%)* | **2.43×** the EMNLP base rate (25.0%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **49.0%** *(90% CI: 35.6%–64.8%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+1.54` log-odds lift) | Cutoffs at EMNLP: Rej `<11.6%` · B-Rej `<28.0%` · B-Acc `<54.5%` · Acc `<73.2%` · Strong `≥73.2%` & Stage 2 `>50%` |
| **Target Venue** | **EMNLP** ($\pi_v = 25.0\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.3-astra` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `81.6%` · Direct Pairwise `19.3%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **46.9%** (`D=-0.06`, 15/32 pairs) | Gate `WARN` · perm `p=0.611` (Award `#3.5` · Oral `#8.5` · Poster `#5.5`) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted EMNLP Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **86.7%** | `██████████░░` | 2.33 | Top quartile of accepted |
| **Methodology** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Experiments** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Clarity** | **93.3%** | `███████████░` | 1.67 | Top quartile of accepted |
| **Veto Resistance** | **73.3%** | `█████████░░░` | 3.67 | Above accepted median |
| **Overall** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+2.712`
- **Cohort-Anchored Relative Score Z-Score:** `+0.88` (candidate `6.97` vs. ref mean `5.44`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2 / 3 wins** (`67%`, mean dominance margin `+0.00` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `2026.emnlp-main.962` | **LOSS** | `-2.0` | Paper B combines a consequential training intervention with substantial, replicated improvements over competitive baselines across diverse tasks, giving it greater demonstrated scientific and practical impact. Paper A contributes an elegant and unusually careful diagnostic, but its strongest evidence establishes teacher imitation while independent human alignment and downstream benefits remain uncertain. |
| `2026.emnlp-main.2044` | **WIN** | `+1.0` | Paper A narrowly wins because its original diagnostic has an exact mathematical cancellation property and its controlled experiments support a carefully bounded scientific conclusion. Paper B delivers stronger practical gains on a broader application problem, but its mechanistic interpretation is less securely established and its methodological novelty is more incremental. |
| `2026.emnlp-main.2483` | **WIN** | `+1.0` | Paper A narrowly wins because its distinctive diagnostic has a precise cancellation guarantee and convergent evidence across three datasets, while its conclusions remain appropriately bounded by the weaker human-alignment results. Paper B has broader potential significance, but uncertainty about what its score actually measures and limited independent validation weaken the foundation of its substantive applications. |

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
1. The distinctive exchange diagnostic and unusually rigorous counterfactual controls earn an upper-tier position, although independent human validation remains inconclusive.
2. The paired exchange diagnostic and unusually rigorous controls earn an upper-tier position despite inconclusive independent evidence of improved emotional understanding.
3. The paired exchange diagnostic and unusually rigorous counterfactual controls provide meaningful scientific value despite inconclusive evidence of independently validated emotional understanding.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Don’t Read Everything: A Curvature-Conditioned Query for Linear Attention | Award | `#1.0` | 20 | `0.072` | Local PDF |
| 2 | Whether LLMs Can Navigate Beliefs and Facts Depends on How You Phrase It | Poster | `#8.0` | 11 | `0.022` | Local PDF |
| 3 | DiscoTrace: Representing and Comparing Answering Strategies of Humans and LLMs in Information-Seeking Question Answering | Award | `#6.0` | 22 | `0.080` | Local PDF |
| 4 | Escaping the KL Agreement Trap in On-Policy Distillation | Oral | `#4.0` | 14 | `0.112` | Local PDF |
| 5 | Rethinking Clustering as a Conversational Supervision Problem | Oral | `#10.0` | 18 | `0.047` | Local PDF |
| 6 | Counteraction-Aware Multi-Teacher On-Policy Distillation for General Capability Recovery with Domain Preservation | Poster | `#6.3` | 17 | `0.100` | Local PDF |
| 7 | A Contextual Measure of Ambiguity in Prescriptive Texts | Oral | `#9.0` | 34 | `0.036` | Local PDF |
| 8 | When Humans and LLMs Disagree: Understanding Human-LLM Disagreement in Learner Intent Annotation for Educational Chatbot Dialogues | Oral | `#11.0` | 26 | `0.133` | Local PDF |
| 9 | Self-Supervised On-Policy Distillation for Omni-Modal Video Captioning | Poster | `#5.7` | 22 | `0.118` | Local PDF |
| 10 | MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation | Poster | `#2.0` | 21 | `0.174` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
