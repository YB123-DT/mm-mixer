# M3ED set 1 · KD weight at T=1

Use original O2 checkpoints for λ=0 and 1. For the 12 new runs, train from scratch on (1−λ) CE + λ KL with the mean distribution of the same three frozen O2 teachers. Only valid training utterances contribute. LR 6.25e-5, dropout 0.4, batch 32 dialogues, 50 epochs. Select checkpoints by validation WF1, then freeze the weight choice by three-seed mean validation WF1 before test replay. All values in the seed columns are test WF1.

| λ | Val WF1 | 0 | 1 | 42 | Test WF1 ± SD | ACC | Δ vs CE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 58.62 | 53.36 | 53.68 | 54.32 | 53.79 ± 0.49 | 54.09 | +0.00 |
| 0.1 | 58.77 | 53.32 | 53.60 | 54.33 | 53.75 ± 0.52 | 53.99 | -0.03 |
| 0.3 | 58.90 | 53.49 | 53.55 | 53.57 | 53.54 ± 0.04 | 53.59 | -0.25 |
| 0.5 | 58.98 | 53.50 | 53.30 | 53.97 | 53.59 ± 0.35 | 53.80 | -0.20 |
| 0.7 | 59.17 | 53.15 | 52.88 | 53.32 | 53.12 ± 0.22 | 53.04 | -0.67 |
| 1.0 | 59.30 | 53.64 | 53.28 | 53.52 | 53.48 ± 0.18 | 53.42 | -0.31 |

Validation selected λ=1. No positive weight exceeded CE on mean test WF1. Test comparisons are descriptive. Results are conditional on the same teacher ensemble.

The biggpu workspace O2_M3ED_F1Weight_20261214 used commit 0983716. Link the original f1 experiment directory as original in a fresh workspace with the training modules and verified M3ED files. Run bash experiments/o2_m3ed/weight.sh on the same host. See [per-class scores and selected epochs](results.json).
