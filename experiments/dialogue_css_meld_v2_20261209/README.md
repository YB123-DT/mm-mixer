# MELD v2 batch/LR grid

Status: formal queue launched in tmux `mm_meld_v2_grid_20261209` after the batch32 one-epoch real-data smoke and fresh prediction replay passed. New physical/auxiliary masks, auxiliary heads after first unimodal L, and train-balanced class weights; keep separate from previous unweighted runs.

- Batch16: lr3e-5/1e-4/3e-4. Batch32: lr3e-5/5e-5/1e-4/2e-4/3e-4.
- Eight runs, seed2025, 50epochs, two causal layers, D256, strict peak test WF1.
- biggpu physicalGPUs0/1/2 only (UUIDs in plan), maximum3 concurrent jobs per GPU, at least6000MiB free before admission. GPU4 prohibited. IEMOCAP on GPU5 is unaffected.
- Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_MELD_V2_20261209`. Parent freezes code and fills `source_commit.txt` before launch.
- Persistent controller: `python pipeline/run_grid.py --plan pipeline/plan.json`; state.json retains commands, GPU mapping, PIDs, source hashes and verified results. Frozen sources must not change.
- Existing outputs/state are rejected; no automatic retries. A job completes only after the fresh-model prediction verifier passes.

Frozen model commit: `fc72d78f30201d070942e1d236e94d449c431343`. Smoke counts, class weights, source/input hashes and prediction verification are recorded in `smoke_config.json` and `smoke_verification.json`. Smoke is excluded from full-budget results.
