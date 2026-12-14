# M3ED feature 1 · exploratory test peaks

Selecting each checkpoint on test gives an optimistic diagnostic. Use the [validation-selected comparison](../weight/README.md) for independent checkpoint selection. The frozen teachers, training data, learning rate, dropout, temperature and seeds are unchanged. Each replay exactly reproduced the earlier validation choice and corresponding test WF1.

| λ | Seed 0 | Seed 1 | Seed 42 | Peak WF1 ± SD | Test WF1 at validation choice | Peak epochs |
|---|---:|---:|---:|---:|---:|---|
| 0.0 | 54.30 | 54.60 | 54.39 | 54.43 ± 0.15 | 53.79 | 8, 14, 8 |
| 0.1 | 54.40 | 54.58 | 54.33 | 54.44 ± 0.13 | 53.75 | 8, 14, 16 |
| 0.3 | 54.01 | 54.38 | 54.19 | 54.19 ± 0.19 | 53.54 | 15, 9, 16 |
| 0.5 | 53.91 | 54.63 | 54.21 | 54.25 ± 0.36 | 53.59 | 8, 9, 7 |
| 0.7 | 54.03 | 54.39 | 54.09 | 54.17 ± 0.19 | 53.12 | 24, 9, 12 |
| 1.0 | 53.91 | 53.95 | 54.08 | 53.98 ± 0.09 | 53.48 | 14, 9, 16 |

Use commit 19d687e with original linked to the f1 directory, previous linked to the weight sweep, and the verified files on biggpu. Run bash experiments/o2_m3ed/peak.sh in an empty run workspace containing the modules. [Per-epoch curves and peak metrics](peaks.json).
