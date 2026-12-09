# IEMOCAP corrected v2 grid

Same corrected source as MELD v2: `fc72d78f30201d070942e1d236e94d449c431343`. Physical auxiliary mask, dropped main mask, auxiliary heads after first unimodal L, and training-only balanced class weights for main/aux CE.

- Batch16: lr3e-5/1e-4/3e-4; batch32: lr3e-5/5e-5/1e-4/2e-4/3e-4.
- Eight new runs, seed2025,100epochs, same native CSS input and all other defaults, strict peak test WF1.
- biggpu physicalGPU5 (`GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62`), at most5 concurrent, minimum6000MiB free before each launch; never GPU4. MELD retains GPUs0/1/2.
- Root `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_IEMOCAP_V2_20261209`. Independent frozen code, logs and outputs; no overwriting old unweighted results. State records source, commands, PIDs and verified results.
- Completion requires all100epochs and fresh-model prediction replay. No automatic retries or extra configurations.

Status: launched in persistent tmux `mm_iemocap_v2_grid_20261209` after a one-epoch real-data smoke. The smoke passed independent train-only class-weight verification and exact fresh-model replay for all 1,623 test utterances. Smoke metrics are excluded from the formal grid. See `launch_state.json` for the launch snapshot; remote `state.json` is authoritative for current progress.
