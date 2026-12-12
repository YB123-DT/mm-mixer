# Four-step classification refinement

This is a controlled adaptation of the two-state idea in [TRM, Figure 3](https://arxiv.org/pdf/2510.04871). It uses four fully differentiable steps, one shared MLD block, one classifier and one optimizer update per batch. It omits truncated recursion and learned halting. All modes start at the same projected, masked input and use no input reinjection.

For R2 and R3 let z be the three-slot feature tensor and y the C logits per utterance. At step one run the shared block and read out y directly. Thereafter use
```
z[k] = MLD(z[k-1] + mask * reshape(B (softmax(y[k-1]) - 1/C)))
y[k] = classifier(flatten(z[k])) + A y[k-1]
```
Both A and B are shared, bias-free and zero initialized. The first term on the second line includes classifier bias. Padding logits are zero. R1 omits both A and B. R1 and R3 average four valid-utterance CE losses. R2 and the prior s4 baseline supervise only the fourth readout. R1 vs s4 and R3 vs R2 isolate supervision. R2 vs s4 and R3 vs R1 isolate the two-state design.

## Reproduction

On biggpu use the s0 environment and an empty directory. The recorded directory is /data2/yb/multimodalERC/MM_Mixer_O2Refine_20261212. Copy these scripts and plan.json alongside o2_iter/setup_iter.py and o2_axes/{prepare,run,launch}.py. The immutable BlockOrder archive and CSS files on that server are required.

1. Run stage.py then test_refine.py with CUDA hidden. The base config retains layers=2 for matching initialization. The saved training.axis_mode sets actual depth to four and selects the variant. Export this AXIS_MODE when loading weights.
2. Recheck UUIDs, GPU availability and prior runs. Run python -u launch.py >jobs.txt 2>&1 on devices 2 and 3. Run bash finish.sh >trace.log 2>&1 to replay on device 0 after all training checks pass. Each job writes logs/<mode>-<dataset>_O2_seed<seed>.log. No other GPUs are selected.
3. Sync checks.json, jobs.txt and the config, history, status, best_test_metrics, verify and trace JSON files per run into results/o2_refine. Run python experiments/o2_refine/report.py at repository root. No raw data or model weights are committed.
