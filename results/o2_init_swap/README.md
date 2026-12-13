# Ses05 O2 initialization diagnostic

[Protocol](../../experiments/o2_init_swap/README.md) · [transplant results](summary.csv) · [policy screen](policies.csv) · [additional seeds](confirmation.csv)

Across the six directed initial-weight swaps per component, M matrices had the largest mean absolute paired change (1.242 WF1 points). Scaled orthogonal initialization lowered sample SD of test peaks from 0.998 to 0.252 for seeds 0/1/42, then from 0.614 to 0.126 for 43/44/45. Across six seeds mean ± SD changed from 71.784 ± 0.764 to 71.822 ± 0.188. Peaks improved in three of six seeds. This is exploratory test selection, with no independent test of generalization or claim of higher accuracy. The observation concerns peak variability only.

All 57 runs finished on biggpu under /data2/yb/multimodalERC using the s0 environment. MM_Mixer_O2InitSwap_20261213 ran python -u start.py (3923452), MM_Mixer_O2InitPolicy_20261213 ran python -u policies.py (3930803), and MM_Mixer_O2InitPolicy_20261213_434445 ran python -u confirm.py (3943199). See jobs.txt in o2_init_swap, o2_init_policy and o2_init_confirm for worker IDs and GPU UUIDs. Each remote directory contains logs/<tag>.log. All checkpoints reloaded exactly. Original controls reproduced all 300 reference epoch WF1 scores.
