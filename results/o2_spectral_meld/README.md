# MELD spectral comparison

[Protocol](../../experiments/o2_spectral_meld/README.md) · [Per seed](scores.csv) · [Six-seed and subgroup metrics](summary.csv)

P0 and P1 obtained 66.265 ± 0.122 and 66.219 ± 0.176 test peak WF1, respectively. P1 improved three of six paired seeds. The lower peak variance observed on IEMOCAP did not carry over to MELD in these runs. Window covers epochs 10–20 inclusive. Class F1, ACC and macro F1 use each seed's selected WF1 checkpoint. Test selection limits generalization claims.

biggpu /data2/yb/multimodalERC/MM_Mixer_O2SpectralMELD_20261213, s0 Python, python -u start.py PID 4123819. See jobs.txt for worker IDs and UUIDs and logs/<tag>.log on the server. Nine new peak checkpoints were reloaded and matched their saved predictions. Three previously replayed P0 results are in ../dialogue_css_block_order_20261211/runs/meld_O2_seed{0,1,42}.
