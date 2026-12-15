# Does utterance alignment matter after matching teacher confidence?

K4 assigns all residual mass to the highest-probability non-target class of the teacher mean. K6 shuffles these identities within the ground-truth class. K7 shuffles within the same class and the same bin of teacher probability on the ground truth (width 0.02). Each utterance retains its exact ground-truth probability and target entropy. Each bin retains its exact rival counts.

| WF1, mean ± sample SD | K4 original | K6 class shuffle | K7 matched shuffle | K4 − K7, 95% interval |
|---|---:|---:|---:|---:|
| IEMOCAP test peak | 73.11 ± 0.11 | 72.02 ± 0.28 | 72.50 ± 0.37 | +0.61 [−1.11, 2.32] |
| M3ED④ test peak | 51.58 ± 0.25 | 50.98 ± 0.60 | 50.94 ± 0.40 | +0.64 [0.26, 1.04] |
| M3ED④ validation-selected test | 51.28 ± 0.15 | 50.53 ± 0.40 | 50.89 ± 0.30 | +0.39 [−0.03, 0.84] |

K4 exceeds K7 in every paired run. Rival assignment appears useful even among examples with similar teacher confidence. Confidence matching partly recovers the loss relative to K6 on IEMOCAP and validation-selected M3ED, with no recovery at M3ED test peaks. Bin matching changes which rivals can be swapped, so these differences cannot quantify a causal share due to confidence. This test concerns single-rival targets and cannot attribute all gains of full distillation.

The mean donor probability gap is below 0.006 for both datasets. About 46% and 56% of residual probability mass moves to a different rival on IEMOCAP and M3ED respectively. Total variation between normalized class-by-rival mass tables is below 0.002 in all six comparisons. One permutation per student seed. Paired bootstrap intervals use 3,000 resamples of 31 or 179 test dialogues conditional on fixed seeds and checkpoints. Test peak selection can inflate scores. Only one IEMOCAP session is evaluated.

Training revision 96d93cd on biggpu, O2_Matched_20261215, tmux kdmatched. Use the same archived dependencies as [K6](shuffle.md) and run `bash shuffle.sh matched` then `bash matched_report.sh` in a new sibling directory. Verified exact reconstruction of K4 targets, six checkpoint checks, and replayed scores. See [individual runs and matching diagnostics](matched.csv) and [paired contrasts](matched_paired.csv).
