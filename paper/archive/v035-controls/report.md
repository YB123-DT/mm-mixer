# P-Accept Evaluation Report: Which Emotion Gets the Remaining Probability? A Controlled Study of Distillation in Multimodal Conversations

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.097` · Peer sources Local PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{51.4\%}$ *(90% CI: [26.2%, 75.8%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{41.8\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **51.4%** *(90% CI: 26.2%–75.8%)* | **2.39×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **41.8%** *(90% CI: 26.7%–58.2%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+1.35` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.2-sol` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `75.9%` · Direct Pairwise `12.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted ACL Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **70.0%** | `████████░░░░` | 4.00 | Above accepted median |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Clarity** | **93.3%** | `███████████░` | 1.67 | Top quartile of accepted |
| **Veto Resistance** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Overall** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+2.254`
- **Cohort-Anchored Relative Score Z-Score:** `+0.96` (candidate `6.83` vs. ref mean `5.40`)
- **Permutation Stability ($\sigma_{perm}$):** `0.100`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **1W-1T-1L** (`50%`, mean dominance margin `+0.17` on $[-3, +3]$) · A/B+B/A swap-consistent `67%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `2026.acl-long.2012` | **LOSS** | `-1.0` | B narrowly wins because its paired evidence and explanation annotations enable a reusable evaluation task even though the reported scores only partially measure grounding. A offers the sharper controlled experiment, but its most convincing result establishes the value of choosing a plausible competitor on one corpus, with weaker evidence that matching it to an individual turn matters. |
| `2026.acl-long.1813` | **TIE (order-flip)** | `+0.0` | Paper A narrowly wins because its controlled interventions establish a bounded result about which class receives teacher probability and expose how much weaker the evidence is for turn-specific matching. EmoS offers a valuable benchmark, but its evaluation leaves the main claim about long-context emotion tracking unresolved. |
| `2026.acl-long.1875` | **WIN** | `+1.5` | A provides a reusable intervention that separates competitor identity from target confidence and shows how a stronger control changes the scientific conclusion. B offers a credible fusion result, but the gap between its stated contrastive objective and its claimed mechanism leaves its more distinctive contribution less well established. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** The matched-target analysis earns a serious discussion, particularly on IEMOCAP. I would decline to champion acceptance because the clearest gain comes against uniformly random competitors, while the more informative confidence-matched comparison remains inconclusive.
- **Veto Risk / Fatal Flaw Audit (`major`):** The main PC veto is insufficient novelty. MM-Mixer repackages familiar components, and the confidence-matched shuffle, the paper's distinctive empirical test, leaves the turn-specific benefit unresolved on both corpora where it is reported.

### Where Your Draft Beats Accepted Peers
- Table 7 and Figure 4 isolate competitor identity at exactly matched per-turn entropy, with IEMOCAP gains of 2.89, 2.12, and 2.57 weighted-F1 points across the three seeds.
- Table 8 checks that the tight shuffle actually perturbs supervision, with mean paired annotated-class confidence differences below 0.006 and residual label–competitor mass shifting by less than 0.002 in total variation.
- Figure 3 shows why a class-conditioned reference matters. Anger has 95.2% raw agreement against 91.2% expected, whereas sadness has 70.4% against 11.6% expected.
- Table 4 holds the student architecture fixed and finds positive full-distillation gains over hard labels in all six paired English runs.

### Highest-Leverage Gaps & Revision Priorities
1. The architecture's incremental contribution is compounded by Table 8's inconclusive test of turn-specific assignment. Both confidence-matched intervals include zero and condition on the fitted checkpoints from a shared teacher pool.
2. The +2.53-point IEMOCAP contrast uses a uniformly random rival that can actively hurt learning. Table 7 gives 70.58 weighted F1 for that control, below Table 4's 71.84 hard-label baseline.
3. IEMOCAP uses one held-out session, and the strongest English comparisons reuse three selected runs out of ten for CSS and SDT. Differing English input representations and exploratory, unadjusted p-values further limit the rankings.
4. Table 5 varies operation order without isolating the value of signed modality mixing or the split speaker branches, and the manuscript supplies no timing or memory measurements for the extra training and attention.

### Blind Comparative Standing Notes
1. The confidence-matched shuffle is a distinctive and rigorous empirical control, and its inconclusive results bound the evidence for turn-specific supervision.
2. The entropy- and confidence-matched interventions make competitor identity a testable scientific question, even though the tightest comparisons leave the turn-specific benefit unresolved.
3. The entropy- and confidence-matched interventions add scientific value even though the closest control leaves the benefit of turn-specific supervision inconclusive.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | QA-MoE: Towards a Continuous Reliability Spectrum with Quality-Aware Mixture of Experts for Robust Multimodal Sentiment Analysis | — | `#6.7` | 15 | `0.090` | Local PDF |
| 2 | JoPR: Joint Emotion Perception and Reasoning for Conversational Emotion Recognition | — | `#6.0` | 13 | `0.118` | Local PDF |
| 3 | EmoS: A High-Fidelity Multimodal Benchmark for Fine-grained Streaming Emotional Understanding | — | `#4.3` | 16 | `0.070` | Local PDF |
| 4 | ERCThinker: Fast-Slow Thinking for Emotion Recognition in Conversation | — | `#11.0` | 16 | `0.094` | Local PDF |
| 5 | Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation | — | `#9.7` | 12 | `0.147` | Local PDF |
| 6 | Beyond Static Alignment: Adaptive Arbitration for Semantic Incongruence in Semi-Supervised Multimodal Sentiment Analysis | — | `#7.7` | 12 | `0.086` | Local PDF |
| 7 | Anchoring the Affective Manifold: Learning Canonical and Disentangled Representations via Generative Cross-Modal Alignment | — | `#8.7` | 10 | `0.085` | Local PDF |
| 8 | Prosody as Supervision: Bridging the Non-Verbal–Verbal for Multilingual Speech Emotion Recognition | — | `#5.0` | 13 | `0.068` | Local PDF |
| 9 | Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation | — | `#1.7` | 18 | `0.094` | Local PDF |
| 10 | Why Do Emotions Change? Appraisal-Guided Reasoning for Emotion–Cause Triplet Extraction in Conversations | — | `#2.3` | 23 | `0.114` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
