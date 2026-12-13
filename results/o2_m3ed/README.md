# M3ED main emotion · validation-selected test scores

[Protocol and rerun notes](../../experiments/o2_m3ed/README.md) · [Per-class scores and epochs](summary.json) · [Configurations](configs.json)

Only f4 was used for all three external baselines. Means and sample standard deviations are over seeds 0, 1 and 42. The three KD students per feature set share the same frozen teacher ensemble.

| Model | Seed 0 WF1 | Seed 1 | Seed 42 | WF1 ± SD | ACC ± SD |
|---|---:|---:|---:|---:|---:|
| f1/ce | 53.36 | 53.68 | 54.32 | 53.79 ± 0.49 | 54.09 ± 1.15 |
| f1/kd | 53.64 | 53.28 | 53.52 | 53.48 ± 0.18 | 53.42 ± 0.31 |
| f2/ce | 51.81 | 52.80 | 51.99 | 52.20 ± 0.53 | 54.32 ± 0.21 |
| f2/kd | 51.11 | 51.54 | 51.57 | 51.41 ± 0.26 | 53.15 ± 0.23 |
| f3/ce | 48.16 | 48.03 | 48.49 | 48.23 ± 0.24 | 50.09 ± 1.45 |
| f3/kd | 48.80 | 48.30 | 48.63 | 48.57 ± 0.26 | 50.49 ± 0.22 |
| f4/ce | 50.78 | 50.71 | 50.95 | 50.82 ± 0.12 | 52.77 ± 0.60 |
| f4/kd | 51.24 | 51.67 | 51.00 | 51.30 ± 0.34 | 53.56 ± 0.57 |
| css | 50.22 | 50.59 | 50.86 | 50.56 ± 0.33 | 52.07 ± 0.11 |
| sdt | 50.00 | 50.09 | 50.40 | 50.16 ± 0.21 | 51.23 ± 0.19 |
| cdcp | 49.43 | 50.12 | 49.82 | 49.79 ± 0.34 | 51.11 ± 0.30 |
