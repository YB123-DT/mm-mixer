# O2 signed modality mixing on IEMOCAP Ses05

[Protocol](../../experiments/o2_spectral/README.md) · [Search and confirmation](summary.csv) · [Per-seed scores](scores.csv)

At dropout 0.5 and LR 0.0003 the first three test peaks averaged 71.953 (P0), 72.002 (P1), 71.876 (P2) and 71.898 (P3). The six-setting search selected 0.0003 for P0 and 0.0005 for P1. On seeds 43/44/45 these selected settings scored 71.616 and 71.455. P1 at 0.0003 achieved 71.848 on the additional seeds. Across six seeds at matched 0.0003, P0 scored 71.784 ± 0.764 and P1 scored 71.925 ± 0.221. Epoch 20–30 means were 70.619 and 70.621. The earlier scaled orthogonal initialization alone scored 71.822 ± 0.188 on these seeds. The present data show limited evidence for added value of maintaining orthogonality beyond initialization. All scores use test selection.

biggpu /data2/yb/multimodalERC/MM_Mixer_O2Spectral_20261213, s0 environment, python -u start.py PID 3957887. Worker PIDs and UUIDs in jobs.txt, logs/<tag>.log on server. The 54 results include 45 new runs and 9 audited reused P0 runs. Every peak was reloaded and verified against 1,623 predictions.
