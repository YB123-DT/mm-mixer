# M3ED feature 1 validation search

[Validation ranking](selection.json) · [Selected test runs](test.json) · [Original comparison](../README.md)

The 12 configurations include the original three runs. Each uses 50 epochs and seeds 0, 1, 42. Rank by the mean of each seed's maximum validation WF1. First vary learning rate at dropout 0.4 and batch 32, then vary either dropout or batch size at the selected learning rate. Freeze the configuration before training three pure KD students. Each student uses the mean probabilities of the three selected CE teachers at T=1 and weight 1. No test scores were generated for rejected candidates in this sweep.

| Model | LR | Dropout | Batch | Seed 0 WF1 | Seed 1 | Seed 42 | Test WF1 ± SD | Test ACC ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original CE | 6.25e-5 | 0.4 | 32 | 53.36 | 53.68 | 54.32 | 53.79 ± 0.49 | 54.09 ± 1.15 |
| Selected CE | 1e-4 | 0.5 | 32 | 53.57 | 53.08 | 53.81 | 53.49 ± 0.38 | 53.66 ± 1.08 |
| Selected KD | 1e-4 | 0.5 | 32 | 52.94 | 52.75 | 52.01 | 52.57 ± 0.49 | 52.33 ± 0.48 |

Mean validation WF1 rose from 58.62 to 58.90. The test improvement did not replicate. Feature set 1 was chosen after the earlier four-set comparison, so this is exploratory.

Run on biggpu in O2_M3ED_F1Tune_20261214 at commit 47cdcdd. Use a fresh workspace with the experiment modules, the original f1 directory linked as original, and the verified M3ED files in the official path. Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.o2_m3ed.tune. The launcher selects host GPUs 0–3 by UUID.
