# Do students reproduce teacher rivals on held-out dialogues?

For every test utterance, remove the annotated class from both the three-teacher probability mean and the student distribution. Agreement counts identical highest remaining classes. Rank correlation averages per-utterance Spearman correlations across all remaining classes. Labels are used only in analysis. Each row averages seeds 0, 1 and 42.

| Target | IEMOCAP agreement / rank / WF1 | M3ED④ agreement / rank / WF1 |
|---|---|---|
| Full teacher mean | 91.29 / .946 / 73.35 | 90.45 / .913 / 51.62 |
| K4 strongest rival | 91.31 / .942 / 73.11 | 89.44 / .873 / 51.58 |
| K7 confidence-matched shuffle | 81.74 / .831 / 72.50 | 86.77 / .821 / 50.94 |
| K6 within-label shuffle | 78.50 / .802 / 72.02 | 86.65 / .899 / 50.98 |
| K5 uniform draw | 70.47 / .619 / 70.58 | 83.97 / .817 / 51.20 |

Test peaks are used for continuity and may inflate performance. Across the five method means, Spearman correlations with WF1 for agreement and rank are .90 and 1.00 on IEMOCAP, .60 and .50 on M3ED④. M3ED④ validation selection gives .60 and .70. These descriptive correlations use only five related conditions. They cannot identify a causal effect of rank fidelity.

## Where agreement helps and hurts

| K4 minus K7, percentage points | Rival agreement | Student ACC when teachers correct | Student ACC when teachers wrong | Overall ACC | WF1 |
|---|---:|---:|---:|---:|---:|
| IEMOCAP peak | +9.57 | +1.44 | −1.28 | +0.70 | +0.61 |
| M3ED④ peak | +2.67 | +1.53 | −1.55 | +0.08 | +0.64 |
| M3ED④ validation selection | +4.09 | +1.68 | −2.46 | −0.27 | +0.39 |

The same teacher mean defines the groups for every student. Its accuracy is 72.77% and 52.82% respectively. When the teacher is wrong, its strongest rival is its prediction, so rival agreement can include shared mistakes. A student may also predict the correct label and still agree on the rival. The conditional accuracy results show a trade-off between retaining correct teacher decisions and correcting errors. They do not establish that students learn the same modality cues. Maximizing agreement alone has limited justification.

## Replay

Run bash retention.sh with retention.py and o2_seedkd/kd.py from a fresh sibling directory of the archived runs on biggpu (O2_Retention_20261215, GPU 2). No training. Verified IEMOCAP teacher hashes and exact predictions, M3ED teacher cache regeneration against the training target SHA256, and recomputed all 45 WF1 scores. See [individual metrics](retention.csv) and [target controls](matched.md).
