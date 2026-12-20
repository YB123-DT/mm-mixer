# Can a constant class offset explain competitor transfer?

Exploratory replay of the confidence-grouped control in ../o2_count_pure and T1_A1. The grouped control preserves each target's primary probability and the aggregate competing mass in its group. It changes entropy as well as assignment. No new training. English checkpoints selected by test WF1. Three seeds share teachers.

On biggpu run replay.py with iemocap and meld separately in /data2/yb/multimodalERC/O2_Boundary_1219 using s0 Python, CPU only. Full predictions checked against saved labels of predictions, T1_A1 probabilities against archived probe. For current-only replay remove downstream history while keeping frozen features. Copy private npz files to ../mm_boundary_private relative to repository root. Run python experiments/o2_boundary/audit.py from repository root with ../mm_probe_1218 available.

For each seed and context condition fit a constant class offset on four dialogue folds to minimize cross-entropy from the full student's probabilities to the adjusted control. Predict the fifth fold. No annotation enters fitting. This is a retrospective mimicry diagnostic, not a supervised WF1 optimizer or independent evaluation.

On turns labeled either i or j, measure AUC for log p(i) minus log p(j). A fixed bias adds the same constant to all these scores, leaving ranks unchanged. Report full minus grouped in percentage points, equal weight per class pair. The first row uses context, second removes downstream history. Pair IDs follow dialogue_mixer/data.py. Focus pairs were chosen after inspecting errors. Pairs share turns and are not independent tests. The observed ranking changes cannot be reproduced by fixed offsets alone, but may reflect seed variation, entropy or checkpoint selection. They do not establish a causal contribution to WF1 or a history-specific effect.

## Equal entropy and seed spread

Run entropy_replay.py iemocap meld f4 in the same CPU directory and environment as replay.py. Transfer only the private *_entropy.npz to ../mm_boundary_private relative to the repo root. Run python experiments/o2_boundary/entropy_audit.py from the repository root. All 27 replays checked against archived WF1. IEMOCAP and MELD use historical test-selected peaks. M3ED f4 uses validation-selected weights.

K4 assigns the entire residual mass to the teacher's strongest alternative. K5 draws uniformly among non-targets. K7 permutes K4 rivals within primary label and 0.02 confidence bin. They preserve each turn's entropy and primary mass. K5 also changes class frequencies. MELD K7 was added in the follow-up below. The full-grouped comparison is not entropy controlled.

|Contrast in macro pair AUROC points|IEMOCAP|MELD|M3ED f4|
|---|---:|---:|---:|
|K4 minus K5|1.593|3.873|1.706|
|K4 minus K7|0.741|2.159|1.227|

entropy.txt reports equal-pair averages for seeds 0,1,42. Every pair score is checked against rank sums. Approximate 95% intervals use a paired leave-one-dialogue-out jackknife on the average across fixed seeds with a normal approximation. They exclude checkpoint selection, random initialization, permutation sampling, and dependence across dialogues. Cross-seed minima compare the lowest arm mean over pairs to the highest control mean over pairs. These are descriptive ranges, not nine independent trials. Seed spread includes control randomization. Evidence concerns ranking on annotated class pairs, not necessarily argmax accuracy, WF1 gains, or dependence on history.

## Matched MELD follow-up and decision audit

On biggpu place meld_match.py and meld.sh in a fresh sibling of O2_Candidate_20261214 and O2_KDHigh_20261213, then run bash meld.sh. This run used /data2/yb/multimodalERC/O2_BoundaryK7_1220, tmux BoundaryK71220, GPU 0, shell PIDs 1327051, 1327062, 1327073. The first launch missed the code import path and exited before training. Only the corrected run was used. See jobs, hashes, environment.txt and meld_K7_{seed}/log on the host. The permutation seed is 20261214 + student seed (the inherited metadata field draw_seed is specific to K5). Reconstruct K4 exactly, permute within class and floor(50*q_y) bins, verify identical sorted probabilities, train and reload. Run entropy_replay.py meld from this directory with CUDA hidden, then update the local private meld_entropy.npz. Run entropy_audit.py and decisions.py from repo root.

The paired training pilot in ../o2_rival_pairing matched two turns with the SAME annotated class and compared two non-targets. The current diagnostic compares two DIFFERENT annotated classes. Neither diagnostic trains a ranking loss. For classes i,j the pair AUC ranks i-labeled against j-labeled examples by log(p_i/p_j). Pair balanced accuracy uses a fixed threshold of zero on the same log odds. Averaging the latter over all unordered pairs equals mean class-balanced recall@k over k=1,...,C-1 (each true label ranked r beats C-r alternatives). The code checks this identity. Macro recall is recall@1. These measures weight classes differently from WF1.

Paired percentile intervals resample whole dialogues 3,000 times with a common draw across seeds, conditional on the chosen checkpoints. A separate check fixes each turn's most probable non-target under the three-CE-model probability mean. This checks whether students beat that particular rival. It uses true labels retrospectively. The teacher pool is shared with student training, so this contrast does not validate rival correctness independently.

All nine matched seed contrasts favor K4 on WF1 and pair AUC. All three conditional dialogue intervals for WF1 include zero. K4 versus K7 changes the chance of beating the fixed teacher rival by +0.41, -0.63 and -0.41 points (IEMOCAP, MELD, M3ED f4). On MELD macro recall rises 3.33 points while accuracy falls 0.19. Thus better pair ranking need not translate into more top-1 hits. No new ranking training was initiated.

## Is the ensemble a better ordering target than the full student?

Run ordering.py from the repository root with the private probe arrays documented in ../o2_context_rival/probes. For each pair of annotated classes a,b, compare all a-labeled and b-labeled turns using D = log(q_ia/q_ib) - log(q_ja/q_jb), with q the mean teacher probabilities or one student's probabilities. Equal weight per class pair. A fix means D_teacher > 0 and D_student < 0, a harm the reverse. Counts are percentage points of all pairs, including when filtered to pairs whose two turns both rank a,b in their top two. These are ordering changes, not utterance corrections. The script checks the signed difference against macro pair AUC including ties. Test-selected English and validation-selected M3ED f4. Dependent pairs, no independent trials or retraining claims.

For a proposed binary cross-entropy matching sigmoid(D_student) to sigmoid(D_teacher), the derivative in D_student is sigmoid(D_student) minus sigmoid(D_teacher). Its two logit-margin updates are opposite. Exact per-turn KL matching already minimizes it. In the binary example with labels a,b, teacher probabilities for a of .60 and .90 and student probabilities .55 and .45, D_teacher=log(1/6), D_student=2 log(11/9). Matching the teacher reverses a correct ordering. Also, adding a constant to both log odds preserves D and can change top-one decisions.

In ordering.txt teacher minus student AUC is negative in all three IEMOCAP seeds and two M3ED f4 seeds. On MELD the positive 0.294 points drops to a contribution of 0.003 points on the student top-two subset. This narrow subset excludes some relevant errors. These results do not justify global teacher order matching and do not rule out other training effects.

## Rival selector check

Run selector.py from the repository root. For each KD seed's incorrect predictions, predict which non-label class it chose. Never use that student's own scores as a selector. KD compares the two other teachers to the probability mean of the two other students. KD-single averages the hits of each of those students individually. KD-all-vs-single compares all three teachers against the same individual-student reference. Half counts come from averaging two hits. Conditional percentile intervals resample dialogues 3000 times. All students share training teachers and examples. This is a retrospective check on finished models, not an independent generalization or early training test.

The three-teacher selector wins against the single-student reference only on f4. Of 100 net additional matches, 89.5 occur when the teacher mean also misclassifies the example. In that stratum the teacher's rival is its own erroneous prediction by definition. Agreement is not a count of recoverable errors. A teacher-picked labeled pair loss softplus(z_r-z_y) equals student hard-negative loss when the two rivals match, with identical gradients away from ties. The first lines of each dataset report mismatch on student errors from the archived audit. These cannot bound differences on correct turns or early epochs.
