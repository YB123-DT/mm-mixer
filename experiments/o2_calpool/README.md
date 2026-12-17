# IEMOCAP six-teacher calibration screen

biggpu, /data2/yb/multimodalERC/O2_CalStudent_1217, GPU 2, job 1598722. Run with /data2/yb/reproduction_envs/s0/bin/python. Existing sibling O2_CalPool_1217 contains recover.py and the output of recover.py iemocap. From an empty sibling directory run pool.py then prepare.py on CPU, bash run.sh and summary.py. Teacher files and data remain on host. Environment, hashes, effective configs and logs are archived there.

Session 4 has 30 dialogues and 1512 utterances. Use the reduced-data seed 42 teachers for the four views. Five folds grouped by dialogue assess calibration conditional on these fixed teachers. calibration.json lists NLL, multiclass Brier and accuracy in that order. Fit each temperature by multiclass NLL, then minimize pooled NLL plus 0.05 times KL(weights || prior), where the prior is [1/2,1/6,1/6,1/6]. This regularizer does not imply a PAC-Bayes generalization guarantee. Fit once on all Session 4 for transfer to the final six teachers trained on Sessions 1–4.

Pool the three TAV probabilities arithmetically first. The other three views use seed 42 each. Verify teacher hashes and exact reconstruction of archived equal targets before applying softmax(sum_v w_v log(p_v)/T_v). Global parameters, no per-turn router. Students use pure KL at temperature 1. English results use the same exploratory test-peak protocol as the archive. The reference of 73.5041 requires 74.0041 for a full half-point gain before rounding.

## Regularized Brier and calibrated geometric pooling

The separate directory on biggpu is /data2/yb/multimodalERC/O2_RegPool_1217. No teachers were retrained. Run reg.py with iemocap, f4 or meldB, inspect the *_reg.json files, then run bash students.sh DATASET GPU using iemocap 2, f4 3 or meld 5 (jobs 1605521, 1605522, 1610279). Run collect_reg.py after reload checks. Use the archived sibling directories referenced in the scripts and the environment in ../O2_ThreeViews_20261215/env.sh. Before reg.py run recover.py meldB in the new directory and recover.py iemocap in O2_CalPool_1217.

All student targets use the same six teachers as the equal control. The TAV view averages three probability distributions. The TV, TA and AV views each use seed 42. targets.py verifies identical reconstruction of the archived equal target before changing fusion.

- IEMOCAP uses existing TAV fold checkpoints for seeds 0, 1 and 42 trained on Sessions 1–3 and evaluated on Session 4. These are final checkpoints, while the archived reduced-view models used checkpoint selection. Changing from the old seed 42 model therefore also changes the checkpoint policy.
- M3ED feature 4 uses all three TAV seeds on official Dev, with student selection by Dev WF1 and independent Test scoring.
- MELD-B is a proxy only. Only seed 42 had an archived TAV calibration teacher trained exclusively on official Train. All four views use that seed on official Dev for fitting. Final student training still uses all six teachers on Train + Dev. English scores follow the exploratory archived test-peak convention.

Fit temperatures independently by multiclass NLL. Use the original probabilities for the validation objective mean((1 - sum_v w_v p_v(y))^2) + 0.05 KL(w || prior). The prior assigns equal mass to each teacher. The three methods are arithmetic pooling with these weights (linear), temperature-scaled log pooling with prior weights (prior), and temperature-scaled log pooling with the same fitted weights (poe). The two log pools have fixed coefficients w_v/T_v. Their comparison with linear changes both temperature and pooling, so it cannot isolate a temperature effect.

WF1 over student seeds 0, 1 and 42, mean ± sample SD

| Pool | IEMOCAP | MELD-B proxy | M3ED④ |
|---|---:|---:|---:|
| Linear | 73.45 ± 0.06 | 66.55 ± 0.09 | 54.47 ± 0.15 |
| Prior | 73.05 ± 0.16 | 66.28 ± 0.11 | 51.93 ± 0.04 |
| PoE + regularization | 73.06 ± 0.18 | 66.45 ± 0.05 | 54.64 ± 0.02 |

No row meets all three thresholds. All 27 student checkpoints passed reload verification.
