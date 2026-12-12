# Shared O2 iteration

Use an empty directory on biggpu. The recorded directory was `/data2/yb/multimodalERC/MM_Mixer_O2Iter_20261212`. Copy this directory's Python, JSON and shell files alongside `prepare.py`, `run.py`, and `launch.py` from the sibling o2_axes directory. The original BlockOrder and O2Axes archives and their CSS input files are required. Use the s0 environment at `/data2/yb/reproduction_envs/s0`.

1. Run `python setup_iter.py` then `CUDA_VISIBLE_DEVICES='' python check_iter.py`. The base configuration retains layers=2 for identical initialization. The saved training.axis_mode controls actual unrolling and reinjection. Set AXIS_MODE to that value before loading in the staged code.
2. Check GPU identities and availability. Run `python -u launch.py >jobs.txt 2>&1` on verified devices 2 and 3. Each of six modes runs both datasets and all three seeds. The queue writes separate logs and run directories. Training reuses the original split, class weights off, cosine, CE and original seed configs.
3. Create `trace/`, run `bash finish.sh` for a serial replay on verified device 0 after training. The replay verifies the selected checkpoint hash, labels, and predictions. Times exclude CPU data loading, evaluation metrics and forward hooks.
4. Sync checks, plan, job log, per-run config, status, history, best_test_metrics and verify JSON, and trace JSON under results/o2_iter. Run `python experiments/o2_iter/report.py` from repo root. Weights and raw predictions remain on biggpu.

Timing replication used the same trace_iter.py invocation in a timing2 directory with links to code, runs, run.py, prepare.py, trace_iter.py on device 2 (GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4). Sync timing2/trace as well. The report uses the median across the six timing estimates per configuration because some individual measurements spiked on device 0. The scores CSV preserves first-pass times.
