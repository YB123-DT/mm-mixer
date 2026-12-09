# IEMOCAP: completed batch/LR grid

All eight runs completed 100epochs and passed fresh-model prediction replay. Seed2025, frozen original dialogue model976ed7e, unweighted CE and pre-L auxiliary heads; this is not the corrected MELD v2 protocol. Selection: strict peak test WF1.

| Batch | LR | Best epoch | WF1 (%) | ACC (%) |
|---:|---:|---:|---:|---:|
| 16 | 3e-05 | 35 | 68.9095 | 68.8848 |
| 16 | 1e-04 | 29 | 69.7124 | 69.8706 |
| 16 | 3e-04 | 8 | 69.4342 | 69.6858 |
| 32 | 3e-05 | 63 | 68.1688 | 68.1454 |
| 32 | 5e-05 | 48 | 68.4667 | 68.3919 |
| 32 | 1e-04 | 33 | 68.6480 | 68.6383 |
| 32 | 2e-04 | 30 | 69.8091 | 69.9938 |
| 32 | 3e-04 | 13 | 70.4956 | 70.3635 |

Best in this single-seed test-selected grid: batch32/lr3e-4, WF1=70.4956. Existing batch8/lr1e-4 reference=69.3828. This is a configuration screen, not a multiple-seed performance claim.
