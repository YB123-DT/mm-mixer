# P-Accept Evaluation Report: Which Competing Emotions Matter in Distillation for Multimodal Emotion Recognition in Conversation?

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.103` · Peer sources Local PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{49.7\%}$ *(90% CI: [22.8%, 76.1%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{40.8\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **49.7%** *(90% CI: 22.8%–76.1%)* | **2.31×** the ACL base rate (21.5%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **40.8%** *(90% CI: 24.6%–58.3%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+1.28` log-odds lift) | Cutoffs at ACL: Rej `<9.4%` · B-Rej `<23.6%` · B-Acc `<48.8%` · Acc `<68.2%` · Strong `≥68.2%` & Stage 2 `>50%` |
| **Target Venue** | **ACL** ($\pi_v = 21.5\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.2-sol` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `67.7%` · Direct Pairwise `19.8%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | Gate `INSUFFICIENT_TIERS`: no contrasted peer tiers (unverified) |
| **Stage 2 Top-Tier Standing** | **N/A** | Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged. |

---

## Dimension Standing vs. 10 Accepted ACL Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **76.7%** | `█████████░░░` | 3.33 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **86.7%** | `██████████░░` | 2.33 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Overall** | **66.7%** | `████████░░░░` | 4.33 | Above accepted median |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+1.999`
- **Cohort-Anchored Relative Score Z-Score:** `+0.72` (candidate `6.40` vs. ref mean `5.34`)
- **Permutation Stability ($\sigma_{perm}$):** `0.115`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2 / 3 wins** (`67%`, mean dominance margin `+0.50` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `2026.acl-long.2012` | **LOSS** | `-1.0` | Paper B narrowly wins because its paired evidence and explanation annotations provide a reusable capability the compared benchmarks lack, even though its baseline gains are modest and grounding is only partially evaluated. Paper A offers the cleaner controlled experiment, but its strongest evidence supports the value of choosing a plausible rival, with the added value of choosing one for the particular turn still uncertain. |
| `2026.acl-long.1813` | **WIN** | `+1.0` | A wins narrowly because its controlled interventions establish that competitor identity matters on IEMOCAP and quantify how much weaker the evidence is for turn-specific matching. B offers a valuable bilingual resource, but its experiments leave the benefits of curation and the central streaming claim unresolved. |
| `2026.acl-long.1875` | **WIN** | `+1.5` | Paper A makes the stronger scientific contribution by experimentally separating competitor identity from teacher confidence and showing how much class-level confusions can explain. Paper B offers a useful fusion result, but its main methodological claims are less cleanly isolated and its contrastive objective is underspecified for ordinary batch compositions. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** The controlled IEMOCAP result and candid reporting of negative findings merit discussion. I would not actively champion acceptance given one held-out IEMOCAP session, a shared teacher pool, and confidence-matched effects compatible with zero.
- **Veto Risk / Fatal Flaw Audit (`major`):** The main novelty veto is that the only distinctive empirical claim, that the teachers' choice adds value when matched to the individual turn, remains unresolved under the strongest control. The architecture is a conventional combination, and its axis-order ablation provides little independent evidence of a meaningful design advance.

### Where Your Draft Beats Accepted Peers
- Table 6 finds 80.33% same-turn teacher agreement versus a 36.34% class-conditioned expectation on IEMOCAP, and Figure 3 shows why raw agreement is misleading for anger, where 95.18% observed agreement compares with 91.24% expected.
- Table 7's entropy-matched intervention and Figure 4's per-seed results establish that competitor identity affects IEMOCAP performance under the single-competitor intervention, with gains of 2.12 to 2.89 WF1 points over uniformly sampled rivals.
- Table 4 holds the architecture fixed and finds that full distillation improves WF1 over hard labels in all six paired English runs. Table 8 then tests a harder control that preserves class-level rival frequencies.
- Table 9 reports no consistent benefit from reweighting competitor probabilities, and the M3ED audio ablation reports a reversal with IS10, giving concrete limits on when distillation helps.

### Highest-Leverage Gaps & Revision Priorities
1. The confidence-matched effects are compatible with zero, and the single-competitor intervention cannot establish how much of the gain from full-distribution distillation comes from turn-specific information.
2. The IEMOCAP random-rival target underperforms hard labels by 1.26 WF1 points, so the headline 2.53-point contrast partly reflects a weak comparator. The evidence comes from one held-out session with a shared teacher pool and one reassignment draw per seed.
3. The mixer is derivative, and Table 5 gives little support for the proposed order. The reported ablations do not isolate the effects of signed modality mixing, separate speaker attention, or the learned gate.
4. Unverified upstream context limits causal comparisons. Differing English feature representations, previously selected CSS and SDT runs, and three-run significance tests further weaken the benchmark ranking.

### Blind Comparative Standing Notes
1. The entropy-matched intervention makes this a rigorous distillation study, even though the strongest control leaves the turn-specific benefit compatible with zero.
2. The entropy- and confidence-matched intervention is a substantive experimental contribution, and its strongest comparisons leave the benefit of turn-specific teacher information unresolved.
3. The entropy-matched intervention is a substantive empirical contribution, but the stronger shuffle control leaves the value of turn-specific teacher information unresolved.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | QA-MoE: Towards a Continuous Reliability Spectrum with Quality-Aware Mixture of Experts for Robust Multimodal Sentiment Analysis | — | `#4.3` | 15 | `0.086` | Local PDF |
| 2 | JoPR: Joint Emotion Perception and Reasoning for Conversational Emotion Recognition | — | `#7.3` | 13 | `0.140` | Local PDF |
| 3 | EmoS: A High-Fidelity Multimodal Benchmark for Fine-grained Streaming Emotional Understanding | — | `#4.7` | 16 | `0.074` | Local PDF |
| 4 | ERCThinker: Fast-Slow Thinking for Emotion Recognition in Conversation | — | `#8.0` | 16 | `0.110` | Local PDF |
| 5 | Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation | — | `#10.0` | 12 | `0.160` | Local PDF |
| 6 | Beyond Static Alignment: Adaptive Arbitration for Semantic Incongruence in Semi-Supervised Multimodal Sentiment Analysis | — | `#8.7` | 12 | `0.077` | Local PDF |
| 7 | Anchoring the Affective Manifold: Learning Canonical and Disentangled Representations via Generative Cross-Modal Alignment | — | `#11.0` | 10 | `0.071` | Local PDF |
| 8 | Prosody as Supervision: Bridging the Non-Verbal–Verbal for Multilingual Speech Emotion Recognition | — | `#2.7` | 13 | `0.070` | Local PDF |
| 9 | Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation | — | `#1.7` | 18 | `0.105` | Local PDF |
| 10 | Why Do Emotions Change? Appraisal-Guided Reasoning for Emotion–Cause Triplet Extraction in Conversations | — | `#3.3` | 23 | `0.134` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
