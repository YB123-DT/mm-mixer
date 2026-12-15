# Does replacing wrong teacher targets help?

Causal O2, probability mean of three teachers, temperature 1, student seeds 0/1/42, fixed input features. The annotation is used only for training targets and retrospective diagnostics. No test-time teacher or label. A teacher error means that the argmax of the **mean** disagrees with the annotation, even if an individual teacher got it right.

## Selective hard labels

Only 473/5810 IEMOCAP and 1262/17427 M3ED④ training utterances qualify. The other 5337 and 16165 soft targets are unchanged in the selective treatments. The true one-hot target receives weight 0 (mean), 0.5 (errors) or 1 (replace) on qualifying examples. The uniform control spreads the same total sum of coefficients as errors across all training examples (0.040706 and 0.036208). This does not match gradient magnitudes. Boundary transfers half the top wrong class mass to the annotation without touching the rest.

| Test peak | Hard fraction on errors | WF1 | Correcting teacher errors | Retaining correct decisions | Saved / lost per seed |
|---|---:|---:|---:|---:|---:|
| IEMOCAP | 0 | 73.35 | 13.12% | 95.85% | 58.0 / 49.0 |
| IEMOCAP | 0.5 | 73.15 | 12.37% | 96.02% | 54.7 / 47.0 |
| IEMOCAP | 1 | 72.47 | 12.97% | 94.92% | 57.3 / 60.0 |
| M3ED④ | 0 | 51.62 | 5.38% | 97.55% | 106.7 / 54.3 |
| M3ED④ | 0.5 | 51.59 | 5.57% | 96.83% | 110.3 / 70.3 |
| M3ED④ | 1 | 51.35 | 7.08% | 94.05% | 140.3 / 132.0 |

The same test ensemble defines both subsets across student recipes. Saved counts teacher errors corrected by a student. Lost counts teacher-correct utterances missed by that student. Counts average over seeds. M3ED validation selection also shows higher correction (4.00% to 5.72%) and lower retention (97.82% to 93.90%) with replacement, with WF1 falling from 51.30 to 51.11. This comparison does not identify the cause of individual errors. Test peaks can be optimistic, especially with many comparisons. IEMOCAP uses one held-out session and historical test-selected teachers.

## Training controls

- release removes the pair-conditional KL when teachers rank a rival first and the student already gives relatively more probability to the annotation. Other KL terms remain.
- change adds a squared penalty on differences between teacher and student sigmoid-transformed changes in log odds of the current true/rival pair from the preceding turn. It omits dialogue starts. Scale 0.5, log odds divided by 2, weighted by teacher pair mass.
- repeat averages two dropout-view KD losses and adds 0.3 times the symmetric pair KL weighted by teacher pair mass. twice uses the same two forwards without that penalty. mixture matches the mean student probabilities. pairmean averages conditional probabilities within the pair and retains separate per-view supervision elsewhere.
- agree transfers half the leading probability gap to the annotation only when the teacher and student predict the same wrong class. stop also triggers for different wrong student classes. Both leave the ordinary KD objective in place on student-correct examples, so the student can still be pulled back toward the teacher.

## Reproduction

Use the same sibling archives as [the strength sweep](strength.md). Copy competition.py, competition.sh, competition_report.py, strength.py, launch.py, m3.py, study.py, agreement.py, conditional_report.py and o2_seedkd/kd.py into each new run directory. Run bash competition.sh with the indicated argument and python3 competition_report.py. On biggpu each queue records PID, GPU UUID, individual seeds, settings, datasets and logs. The host GPU 4 is excluded.

| Directory | Training version | Argument | tmux | Seed records |
|---|---|---|---|---|
| O2_Competition_20261215 | 21b6cd2 | omitted | kdcmp | [first three losses](competition.csv) |
| O2_HardRival_20261215 | d07bfcd | hard | kdhard | [hard-label mixtures](hard.csv) |
| O2_ReplaceRival_20261215 | 5c38d8a | replace | kdreplace | [complete replacement](replace.csv) |
| O2_PairViews_20261215 | b123b66 | views | kdviews | [two-view controls](views.csv) |
| O2_JointRival_20261215 | 9c80420 | joint | kdjoint | [joint errors](joint.csv) |

For correction diagnostics, use the archived directories above and correction.sh with correction.py and retention.py as in [the original replay](retention.md). Arguments are the healthy GPU index, output stem and mode list. The first three losses were replayed from O2_HardRival_20261215 using modes release change repeat. The other replays use uniform errors boundary, replace, or agree stop in their respective directories. Replay files are [first](competition_replay.csv), [hard](hard_replay.csv), [replace](replace_replay.csv) and [joint](joint_replay.csv). Simple two-view controls have WF1 records only. Run python3 experiments/o2_e/correction_report.py from the repository root for the [combined audit](correction_summary.csv).

## Interpretation

Across 12 variants and 72 new trainings, no recipe improves mean WF1 over the full teacher mean on both IEMOCAP test peaks and validation-selected M3ED④. Uniform mixing gives only +0.0065 and +0.0133 on the two test peaks and loses 0.0734 on validation-selected M3ED. Repeat improves over twice on IEMOCAP by 0.36 points but falls 0.03 below ordinary KD. Joint correction (agree) loses 0.34 on IEMOCAP, gains 0.05 at the M3ED peak and loses 0.08 with validation selection. The small peak differences are exploratory and do not justify replacing standard KD.
