# Run A fixed cosine-LR screen

The user updated the scope before the earlier46-run, two-stage grid was launched. That old grid is deferred and is not part of this execution. The active plan contains12 new runs:

| Dataset | Batch | Hidden dimension | Layers | Dropout | Initial LR | Epochs |
|---|---:|---|---:|---:|---|---:|
| IEMOCAP |32|256,512|2|0.5|2e-4,3e-4,4e-4,5e-4|100|
| MELD |32|256|2|0.5|1e-5,3e-5,5e-5,1e-4|50|

All runs use seed2025, native CSS feature pickles, Run A physical auxiliary masks and input-projection auxiliary heads. Temporal mixing, speaker decoupling, dynamic modality mixing and auxiliary/entropy guidance stay enabled. Class weights remain off. Fixed settings: eight heads, FFN ratio4, attention dropout0.1, auxiliary coefficient0.3, modality dropout0.1, AdamW weight decay1e-4, one CPU thread. Data splits and the requested strict peak test-WF1 checkpoint selection stay unchanged.

Every run explicitly selects `--lr-scheduler cosine`: `CosineAnnealingLR`, `T_max` equal to its epoch budget, `eta_min=0`, stepped once after each epoch. There is no minimum-LR grid. Existing training commands retain the default scheduler `none`; this queue requires the parent's updated scheduler implementation and verifier. WF1 targets71.5 on IEMOCAP and66.3 on MELD are aspirations, not completed results or guarantees.

Server: biggpu; remote root `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_RunA_Cosine_20261209`. The parent freezes model code under `code/`, records its full Git hash in `source_commit.txt`, and supplies `pipeline/verify_result.py`. Model source, plan, queue and verifier hashes stay frozen throughout. Each run has its own output directory and logs, with commands, effective settings, PIDs, GPU UUIDs and states recorded in `state.json`. `summary.json` refreshes completed metrics, parameter counts, failures and status counts.

Only physical GPUs0/1/2/3 are allowed; UUID identity is checked before every launch. GPU4 is forbidden. The queue permits at most3 of its own processes per GPU, including replay verifiers, and at most4 total compute processes after counting external PIDs. At least8000MiB free is required before admission. Launches are staggered10seconds; datasets and IEMOCAP dimensions are interleaved. GPU2/3 are preferred when occupancy and memory permit. Batch sizes and budgets are never changed to fit memory.

Existing state, logs or output directories cause refusal. There are no automatic retries; failed runs remain visible. A run is completed only after its full epoch budget and fresh-model exact prediction replay, including the parent's LR-schedule checks. The queue finishes after all12 runs reach terminal states. Launch through persistent tmux after real-data checks:

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

Status: launched in persistent tmux `mm_run_a_cosine_20261209` at 2026-12-09 13:34:28 UTC. Frozen source `3132422` (full hash in launch state). Both two-epoch real-data smokes passed exact prediction replay and independent LR-curve/checkpoint checks. Peak reserved memory: IEMOCAP dim512/batch32 2534MiB; MELD dim256/batch32 312MiB. Smoke scores are excluded from formal results. Remote state.json is authoritative for live progress; local launch_state.json is a historical snapshot. Collect all terminal results with `python experiments/dialogue_css_run_a_cosine_20261209/collect_results.py`.

Completed: all12 full-budget runs passed exact prediction replay and LR-schedule verification. Final configurations, LR histories, class scores and comparisons are in [results](../../results/dialogue_css_run_a_cosine_20261209/README.md).
