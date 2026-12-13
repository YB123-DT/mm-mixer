# Relaxed orthogonality on Ses05

[Method](../../experiments/o2_relax/README.md) · [Per seed](scores.csv) · [Summary](summary.csv)

P1 remained ahead of all three variants by 0.022–0.033 WF1 points across six seeds. Peak sample SD increased from 0.221 to 0.263–0.280. At 10% and 30% the peak predictions differed on just one utterance for seed 44 and none for the other seeds. Per seed the corresponding numbers of epochs with different WF1 were 53, 63, 55, 70, 57 and 65 in seed order 0/1/42/43/44/45. The experiment tests this symmetric stretch parameterization at a fixed learning rate, with no independent test set.

biggpu /data2/yb/multimodalERC/MM_Mixer_O2Relax_20261213, s0 environment, python -u start.py PID 4110541. Worker IDs and GPU UUIDs in jobs.txt and logs in logs/<tag>.log on the server. All 18 new peaks verified on reload.
