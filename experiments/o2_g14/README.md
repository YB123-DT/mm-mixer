# O2 student geometry screen

Frozen TAV teachers, T=1 and pure forward KL. No extra inference branch. Predeclared trigger for G5 is a strictly positive mean WF1 change in all three datasets for G1 or G2, or nonnegative changes in all three and a Macro-F1 increase of at least 0.5 points on one dataset with positive changes on all three seeds there. This is a screening heuristic, not a statistical significance test.

| Variant | Training |
|---|---|
| G0 | Reuse frozen-teacher KL baseline |
| G1 | Add 0.05 supervised contrastive loss, temperature 0.1. Normalize after a training-only 768 to 128 linear projection. Use valid turns in the batch, exclude self, skip anchors without positives. |
| G2 | Same projected unit vectors, add 0.05 CE on cosine logits with one trainable unit-normalized prototype per class, temperature 0.1. All classes enter the denominator even when missing in the batch. |
| G3 | SAM radius 0.05 on KL with original AdamW as base optimizer. Restore CUDA RNG for the second forward. Restore exact weights before the optimizer step and clip second gradients to norm 1. |
| G4 | Mix only valid final vectors immediately before classification with a random permutation and independent Beta(0.2,0.2) draws per turn. Apply the identical interpolation to frozen mean probabilities. Optimize KL on the mixed examples only. A linear classifier makes this equivalent to mixing logits before softmax. |

All four train for the G0 budget with unchanged optimizer, dialogue batch size and cosine decay. Light heads use a forked RNG. English test peaks follow the archived exploratory run protocol and do not give independent validation. M3ED f4 uses official Dev WF1 to select a checkpoint and evaluates Test after reloading. Epoch means are not onset estimates of overfitting. Macro is the unweighted average of per-class F1 (all defined labels), measured at the WF1-selected epoch. M3ED Fear is label index 5. Differences are computed before rounding.

## Reproduction

biggpu, /data2/yb/multimodalERC/O2_G14_1217, scheduler PID 1507655. Run with /data2/yb/reproduction_envs/s0/bin/python. Prepare a fresh sibling directory with these scripts. Copy experiments from O2_Struct_1217/f4_0. For each English dataset copy code/, kd.py, DATASET.pt, DATASET.json from O2_Struct_1217/DATASET_0 and link base to the corresponding O2_KDHigh_20261213/DATASET/base. Preserve the adjacent original archives for M3ED and the G0 metrics. In the new directory run check.py on a healthy visible GPU, then launch.py. Slot limits and GPU UUIDs in launch.py are host-specific. Do not run in a directory with incomplete jobs. Per-run config.json, log, best.pt and result.json remain on the server, along with hashes, environment.txt and queue.log. Check logs and the full count of 45 rows (9 reused, 36 new) with collect.py then run report.py. Only aggregate and per-seed metrics are published.
