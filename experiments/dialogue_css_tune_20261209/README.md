# IEMOCAP batch size / learning rate

Fixed seed2025, 100epochs, causal two-layer dialogue model at frozen commit `976ed7e`; all settings except dialogue batch size and learning rate remain unchanged. Selection follows the requested strict peak test WF1 diagnostic protocol.

Grid: batch4/8/16 × lr3e-5/1e-4/3e-4. The verified batch8/lr1e-4 reference (WF1 69.3828, epoch13) is reused; eight new runs are planned. Each configuration has its own output directory. Different batch sizes imply different update counts per epoch; epoch budgets stay fixed.

Server: biggpu, physicalGPU5 `GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62`; physicalGPU4 excluded. Maximum five tuning jobs concurrently; require 6000MiB free before each launch. Existing MELD run remains active.

Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_Tune_20261209`. Status file `state.json` records commands/PIDs and verified results. Completed jobs require fresh-model prediction replay. No automatic retries, extra seeds or architecture changes.

Status: superseded at the user's request by the batch16/32 grid. Five partially trained batch4/8 jobs were stopped and excluded from completed comparisons; the three unstarted batch16 configurations were transferred to the replacement queue. Source artifacts are retained on biggpu.
