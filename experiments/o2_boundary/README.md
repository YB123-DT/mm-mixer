# Can a constant class offset explain competitor transfer?

Exploratory replay of the confidence-grouped control in ../o2_count_pure and T1_A1. The grouped control preserves each target's primary probability and the aggregate competing mass in its group. It changes entropy as well as assignment. No new training. English checkpoints selected by test WF1. Three seeds share teachers.

On biggpu run replay.py with iemocap and meld separately in /data2/yb/multimodalERC/O2_Boundary_1219 using s0 Python, CPU only. Full predictions checked against saved labels of predictions, T1_A1 probabilities against archived probe. For current-only replay remove downstream history while keeping frozen features. Copy private npz files to ../mm_boundary_private relative to repository root. Run python experiments/o2_boundary/audit.py from repository root with ../mm_probe_1218 available.

For each seed and context condition fit a constant class offset on four dialogue folds to minimize cross-entropy from the full student's probabilities to the adjusted control. Predict the fifth fold. No annotation enters fitting. This is a retrospective mimicry diagnostic, not a supervised WF1 optimizer or independent evaluation.

On turns labeled either i or j, measure AUC for log p(i) minus log p(j). A fixed bias adds the same constant to all these scores, leaving ranks unchanged. Report full minus grouped in percentage points, equal weight per class pair. The first row uses context, second removes downstream history. Pair IDs follow dialogue_mixer/data.py. Focus pairs were chosen after inspecting errors. Pairs share turns and are not independent tests. The observed ranking changes cannot be reproduced by fixed offsets alone, but may reflect seed variation, entropy or checkpoint selection. They do not establish a causal contribution to WF1 or a history-specific effect.

## Equal entropy and seed spread

Run entropy_replay.py iemocap meld f4 in the same CPU directory and environment as replay.py. Transfer only the private *_entropy.npz to ../mm_boundary_private relative to the repo root. Run python experiments/o2_boundary/entropy_audit.py from the repository root. All 24 replays checked against archived WF1. IEMOCAP and MELD use historical test-selected peaks. M3ED f4 uses validation-selected weights.

K4 assigns the entire residual mass to the teacher's strongest alternative. K5 draws uniformly among non-targets. K7 permutes K4 rivals within primary label and 0.02 confidence bin. They preserve each turn's entropy and primary mass. K5 also changes class frequencies. No MELD K7 archive was found. The full-grouped comparison is not entropy controlled.

|Contrast in macro pair AUROC points|IEMOCAP|MELD|M3ED f4|
|---|---:|---:|---:|
|K4 minus K5|1.593|3.873|1.706|
|K4 minus K7|0.741|unavailable|1.227|

entropy.txt reports equal-pair averages for seeds 0,1,42. Every pair score is checked against rank sums. Approximate 95% intervals use a paired leave-one-dialogue-out jackknife on the average across fixed seeds with a normal approximation. They exclude checkpoint selection, random initialization, permutation sampling, and dependence across dialogues. Cross-seed minima compare the lowest arm mean over pairs to the highest control mean over pairs. These are descriptive ranges, not nine independent trials. Seed spread includes control randomization. Evidence concerns ranking on annotated class pairs, not necessarily argmax accuracy, WF1 gains, or dependence on history.
