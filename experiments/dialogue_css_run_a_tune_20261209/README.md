# Run A two-stage tuning (deferred before launch)

Both datasets keep seed2025, native CSS features, causal history, strict peak test WF1, physical auxiliary masks and input-projection auxiliary heads. All four Run A component switches stay enabled; class weights remain off. No loss, feature or architecture implementation is changed.

1. Capacity stage: all12 combinations of dim256/384/512 × layers2/3 × dropout0.3/0.5. Auxiliary loss coefficient stays0.3 and modality dropout stays0.1.
2. Auxiliary stage: after every capacity run for one dataset is completed and replay-verified, select the highest test WF1 capacity configuration. Exact ties select the earliest canonical dim/layers/dropout product order. At this fixed capacity, evaluate auxiliary coefficient0.1/0.2/0.3/0.5 × modality dropout0/0.1/0.15. The0.3/0.1 point reuses the verified capacity winner; the other11 points train from scratch.

This yields24 logical settings per dataset,23 distinct new runs per dataset,46 total new runs and2 reused references. It is a staged search, not the full144-setting joint Cartesian product per dataset. The completed original Run A results remain a separate comparison because its dropout0.4 is outside the requested grid.

IEMOCAP retains batch32, LR3e-4 and100epochs; MELD retains batch8, LR1e-4 and50epochs. Both use eight heads, FFN ratio4, attention dropout0.1, AdamW weight decay1e-4 and one CPU thread per process. No batch size, learning rate or training budget is adapted for admission.

Server: biggpu. Only physical GPUs0/1/2/3 are allowed; exact UUIDs are verified before each admission. GPU4 is forbidden and GPU7 is reserved for the separately authorized CSS evaluation. The controller permits at most3 of its own processes per GPU, including replay verifiers, and at most4 total compute processes after accounting for external PIDs. At least8000MiB must be free before each launch; launches are staggered10seconds. Healthy GPUs2/3 are preferred when occupancy and memory permit. Parent must validate largest configurations before launch.

Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_RunA_Tune_20261209`. Parent prepares independent `code/`, `pipeline/`, `logs/`, `runs/`, the full `source_commit.txt`, and the existing `pipeline/verify_result.py`. Frozen model, plan, queue and verifier hashes are checked throughout. Launch in persistent tmux:

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

`state.json` records every command, environment, PID, GPU, configuration, phase, selected capacity and reused result. `summary.json` is refreshed with phase/count/result information. Existing state, logs or outputs cause refusal; there are no automatic retries. A failed capacity run blocks that dataset's dependent auxiliary stage after its capacity jobs terminate; the other dataset continues. Completion requires the full budget plus fresh-model exact test-prediction replay. Failed and missing results remain visible; no benefit is presumed.

Status: deferred before any remote launch. The user replaced this search with a fixed BS32/dropout0.5/Cosine LR grid on both datasets. This plan and its tests are retained as prepared artifacts only; no jobs from this plan were submitted. Active plan: ../dialogue_css_run_a_cosine_20261209/.
