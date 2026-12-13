# Causal O2 sensitivity on Ses05

Exploratory test-selected peaks. See [protocol](../../experiments/o2_seed_split/README.md), [per-run metrics](scores.csv), [observed variance decomposition](effects.csv) and [previous LR sweep](../o2_kdtune/scores.csv).

Across 27 combinations at 0.0003, initialization alone accounts for 48.70% of peak variance, order for 4.13%, GPU randomness for 1.51%, and interactions for 45.67% (rounded). Initialization means for 0/1/42 are 72.416/71.389/71.848. All three original 100-epoch WF1 trajectories matched exactly.

EMA reduced mean absolute epoch-to-epoch movement from 0.955 to 0.253 points and raised mean WF1 over epochs 20–30 from 70.742 to 71.124. It lowered mean peak from 71.884 to 71.716, improving 10 of 27 peaks. Across-cell peak SD fell from 0.614 to 0.582. At LR 0.0004 the three diagonal raw peaks averaged 71.816 with sample SD 0.486. The prior 0.0005 setting has the most stable peak among these three LR settings for the three diagonal seeds. This does not establish stability on new seeds or splits.

Server biggpu, /data2/yb/multimodalERC/MM_Mixer_O2SeedSplit_20261213, s0 Python, python -u launch.py, PID 3908252. See jobs.txt for worker PIDs and GPU UUIDs, logs/<tag>.log on the server for stdout. Both checkpoints reloaded per run.
