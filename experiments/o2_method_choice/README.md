# Does exchange scoring help choose supervision?

Retrospective O2 comparisons. CPU replays on biggpu under O2_MethodChoice1221 with run.sh and replay.py. weights.txt contains dataset, arm, seed, reproduced WF1, SHA256 for 42 reloaded checkpoints. IEMOCAP uses test peaks, M3ED feature 4 uses validation selection. Reuse CE/KD and four independent matching references from o2_cross_pair. From repo root run compare.py with private exports in ../mm_methods1221 and existing cross-pair caches, then report.py. No new training.

CE is hard supervision, KD is the full three-teacher mean. K4/K5 assign residual mass to the leading/random rival. K6/K7 shuffle within label or label plus confidence bin. Z1/Z2/Z3 standardize teacher/student/both logits for KD. Scores average individual checkpoints (0,1,42). Four references (CDCP 42/0/1, SDT) are averaged equally for paired scores. Hit counts any secondary vote among eligible noninitial turns; JS is in nats times 100. Full and single are human exchange advantages on the same ordered pairs. Gain subtracts single from full. intervals.csv instead contrasts direct hit rates with 3000 paired dialogue bootstrap draws, conditional on checkpoints. Exploratory, unadjusted.

For each of 100 overlapping random dialogue half splits, select a method on one half and measure it on the other. Width .005 restricts to within 0.5 WF1 points of the best method. Width 1 allows all. No pair spans the two halves. These splits do not undo prior test selection. The exercise tests decisions among supervision variants within one backbone, not independent architectures.

Exchange scores can change rankings but did not consistently improve held-half human hit over WF1. On IEMOCAP, the K4 vs K5 hit advantage is 10.20 points with history and 10.23 without downstream history. On M3ED both gaps are small. Neither interaction excludes zero. Do not infer that all contextual information was removed upstream.

## What does exchanging add to a history ablation?

Run decompose.py from repo root. For each ordered pair (i,j), compare two students first by whether human votes for i support their own predicted rivals, then by whether votes for i support their partners' rivals. Both contrasts use the same turns and multiplicities. Net is direct minus swapped. The full rows use contextual predictions. History rows take full minus isolated first. The label_only_history control predicts the majority rival per primary class from KD predictions on the opposite dialogue fold, separately for each input condition. Within-fold pairs share those class predictions, so net cancels exactly even if direct agreement changes.

For K4 vs K5 on IEMOCAP the 13.04 pp direct advantage on matched pairs is accompanied by 11.42 pp on exchanged assignments. The net is 1.61 pp [-2.20,6.03]. Giving each matched source turn equal total weight instead yields 10.03 vs 9.68, net 0.35 [-2.72,3.81]. Unmatched turns do not enter these estimates. M3ED f4 gives -0.22 vs +0.79, net -1.01 [-1.92,-0.17]. Its history interaction is +0.17 [-0.67,1.03]. Neither contrast identifies a causal effect of history. Swapped agreement includes all shared matching characteristics and chance agreement, not just label priors.

Mean rows average four reference estimates within each of 3000 dialogue bootstrap draws. Use product multiplicities for both dialogue endpoints. Turn-balanced rows hold inverse degrees fixed at original graph values. Intervals are exploratory, without multiplicity correction, and conditional on checkpoints and matched graphs. Differences use unrounded values.

## Retrospective teacher choice on IEMOCAP

From O2_KDStage_20261214 on biggpu run teacher_export.py with the s0 Python, CUDA_VISIBLE_DEVICES empty, AXIS_MODE=baseline and PYTHONPATH=$PWD/code:$PWD. Pass the private npz output path as argument, place it at ../mm_teacher_select1222/mm_teacher_select1222.npz relative to the repository, then run python experiments/o2_method_choice/teacher_choice.py from the repo root. Uses the same private dependencies as compare.py.

[Teacher scores and student means](teacher_choice.csv) use pooled teacher probabilities, four equally weighted reference pairing scores and three independently trained student seeds per condition. Count uses nested seeds 0,1,42,43,44 and archived test peaks. Stage uses fixed 100-epoch students separately. Spearman correlations are descriptive within five overlapping configurations per sweep. The same Session 5 dialogues contribute to teacher and student scores. This cannot validate prospective selection or quantify retrieval effects.
