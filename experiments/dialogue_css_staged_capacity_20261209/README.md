# Run A staged capacity and regularization tuning

Both datasets retain batch32 **dialogues**, seed2025, native CSS features, causal history, unweighted CE, physical auxiliary masks and projection-level auxiliary heads. Every Run A component remains enabled. IEMOCAP fixes LR5e-4 and100epochs; MELD fixes LR3e-4 and50epochs. Cosine uses `T_max=epochs`, `eta_min=0`, one step after each epoch. Heads8, FFN ratio4, attention dropout0.1 and AdamW weight decay1e-4 stay fixed.

The pipeline changes one parameter at a time:

| Stage | Candidates | Fixed while selecting |
|---|---|---|
| dim |256,384,512|layers2, dropout0.5, auxiliary0.3, modality dropout0.1|
| layers |2,3,4|selected dim, dropout0.5|
| dropout |0.3,0.4,0.5|selected dim and layers|
| auxiliary coefficient |0.1,0.2,0.3,0.5|selected dataset-specific capacity/dropout, modality dropout0.1|
| modality dropout |0,0.1,0.15|selected capacity/dropout and shared auxiliary coefficient|

Dim, layer and dropout stages progress independently for each dataset, but a stage starts only after every candidate in its preceding stage is completed and replay-verified. Exact stage-score ties use the first candidate in the listed order. The auxiliary stage waits until both datasets finish dropout selection; this is a one-dimensional auxiliary sweep, not a joint auxiliary×modality grid.

Auxiliary and modality-dropout choices are **shared across the two datasets**. For each candidate, compute each dataset's WF1 change from the corresponding default anchor (auxiliary0.3 or modality dropout0.1). Select the largest equal-weight mean change. Ties prefer the better worst-dataset change, then the default, then the smaller numeric value; mean/worst scores are rounded to1e-12 only for floating-point tie comparison. The report retains dataset-specific optima as well as this shared compromise. A shared setting is not guaranteed to maximize both individual datasets.

There are32 logical candidate evaluations, with at most21 distinct new runs if the three valid existing dimension references and each stage's anchor are reused. Initial references are the completed IEMOCAP dim256 and512 Cosine runs at LR5e-4, plus the completed MELD dim256 LR3e-4 run. Each reuse verifies configuration signature, data hash, standard train/test selection, full epoch budget, saved peak metrics, exact-replay/LR proof and checkpoint hash. Computation source hashes (model/loss/data and module entrypoints) must match. The only allowed prior `train.py` difference is the parent-validated CLI addition of layer4; its original source hash and proof paths remain recorded. No old weights or results are overwritten. Reused logical records point to the verified original output.

Server: `biggpu`. Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_StagedCapacity_20261209`. Code, plan, verifier and queue are frozen by hash; source commit is in `source_commit.txt`. The controller uses physical GPU UUIDs for healthy GPUs0/1/2/3/5/6/7, **never GPU4**. Before every launch it rechecks at least10000MiB free, at most3 own and4 total compute processes per card, and skips a card at≥90% utilization when unrelated processes occupy it. Healthy low-occupancy cards are preferred; launches are staggered five seconds. The parent validates the largest512×4-layer model's peak memory before formal launch. Batch size, precision, LR and budgets are not changed for admission.

`state.json` and `summary.json` record every stage, original/reused run, command, PID, environment, physical GPU, configuration, selected score and shared-selection deltas. Each fresh run has independent logs and outputs. Completion requires its full budget plus `verify_result.py` exact prediction replay and LR-schedule checks. Failed candidates remain visible, are not retried automatically, and block dependent stages. The other dataset's already independent capacity stages continue; shared stages cannot start with a failed required branch. Existing controller state causes refusal rather than duplicate submission.

The queue exposes import-safe pure helpers for stage generation, signature deduplication, individual/shared selection and phase transitions. Parent launches it in persistent tmux after code checks, reuse validation and real-data memory probes:

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

Status: launched at 2026-12-09 15:04:17 UTC in persistent tmux `mm_staged_capacity_20261209`. Frozen model commit `06d089c` (full hash in source_compatibility.json). Both dim512/layer4 two-epoch real-data probes passed exact prediction replay and LR checks; peak reserved memory was5484MiB on IEMOCAP and1022MiB on MELD. All three original references passed preflight validation. Local launch_state.json is a historical snapshot; remote state.json is authoritative. Collect terminal results with `python experiments/dialogue_css_staged_capacity_20261209/collect_results.py`. Expected improvements are hypotheses. Actual parameter counts must come from the selected model/configuration; the largest architecture need not be1/6–1/10 of CSS/SDT.

The prior IEMOCAP dim512 lower-LR points (2e-4/3e-4) remain in the completed Cosine report as supplementary evidence; they are not mixed into this fixed-LR dimension selection. No duplicate training is submitted for them.

Completed: all32 logical evaluations terminated successfully (21 new trainings,11 reuses). Both datasets selected dim256/layers2/dropout0.5/auxiliary0.3/modality-dropout0.1; no new score exceeded the prior references. All candidate histories, selections and replay/LR proofs are in [results](../../results/dialogue_css_staged_capacity_20261209/README.md).
