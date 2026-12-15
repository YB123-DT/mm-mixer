# Does the competing emotion need to match the utterance?

O2 students, pure probability distillation, T=1, seeds 0/1/42. K4, K5 and K6 preserve each training utterance's ground-truth probability and put all remaining mass on one rival. Sorted targets and entropy are identical across these three treatments. K6 permutes the strongest rival within each annotated class, preserving exact rival counts but changing their pairing with utterances and residual mass. The permutation retains the original rival by chance on 53.7% of IEMOCAP and 40.9% of M3ED④ examples on average.

| Target | IEMOCAP test peak | M3ED④ validation-selected test | M3ED④ test peak |
|---|---:|---:|---:|
| Full teacher mean | 73.35 ± 0.05 | 51.30 ± 0.34 | 51.62 ± 0.51 |
| K4 strongest rival | 73.11 ± 0.11 | 51.28 ± 0.15 | 51.58 ± 0.25 |
| K6 shuffled within label | 72.02 ± 0.28 | 50.53 ± 0.40 | 50.98 ± 0.60 |
| K5 uniformly drawn rival | 70.58 ± 0.36 | 51.14 ± 0.55 | 51.20 ± 0.45 |

WF1 in percent, mean ± sample SD. Differences use unrounded scores. K4 beats K6 for all paired seeds. The mean difference is +1.08 on IEMOCAP (95% paired dialogue bootstrap interval −0.76 to +2.84) and +0.75 on M3ED④ (+0.33 to +1.20), or +0.60 (+0.24 to +1.00) under test peak selection. The latter protocol follows prior comparisons and can overestimate performance.

The results suggest that pairing rivals with utterances matters beyond matching class frequencies. They do not establish a unique mechanism. K6 underperforms K5 on M3ED④, where K4 also has an uncertain advantage over K5. The intervals condition on the trained seeds and chosen checkpoints, using 3,000 paired resamples of 31 and 179 test dialogues. They exclude uncertainty from retraining and selection. Each student seed uses one random assignment per control.

## Audit

Training revision 2b0c88e on biggpu in O2_Shuffle_20261214. Run shuffle.sh in a fresh sibling of the archived runs with the o2_e scripts, o2_seedkd/kd.py and o2_candidate/paired.py, then shuffle_report.sh. Reused full means and exact matched IEMOCAP K4/K5 runs. All 12 new runs passed checkpoint verification. Recomputed WF1 from saved IEMOCAP predictions and CPU replay of both M3ED checkpoints. See [individual runs](shuffle.csv) and [paired differences](shuffle_paired.csv). The f4 rows in the paired file use validation selection and f4_peak uses test selection.
