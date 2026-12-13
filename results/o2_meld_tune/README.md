# MELD P1 search and paired comparison

[Protocol](../../experiments/o2_meld_tune/README.md) · [Per seed and class](scores.csv) · [Grid and six-seed comparisons](summary.csv)

The P1 screen selected LR 0.000075 and dropout 0.5 with mean test peak WF1 of 66.267 on 0/1/42. On 43/44/45 this scored 66.137 versus 66.238 at the original setting. Across six seeds P1 scored 66.202 ± 0.240 versus its original 66.219 ± 0.176. P0 at the selected setting scored 66.317 ± 0.201 and won four pairs. This is a test-selected exploratory comparison.

biggpu /data2/yb/multimodalERC/MM_Mixer_O2SpectralMELDTune_20261213, s0 environment, python -u start.py PID 4131547. See jobs.txt for UUIDs and PIDs and logs/<tag>.log on server. All 51 fresh peaks were reloaded and matched saved predictions. Six original P1 records from ../o2_spectral_meld are included by reference.
