# Run A: fixed dim256 LR extension

Eight new runs, seed2025, batch32 dialogues, dim256, layers2, dropout0.5 and Cosine; all other Run A settings match the completed Cosine grid. IEMOCAP100epochs: LR6e-4/7e-4/8e-4/1e-3. MELD50epochs: LR1.5e-4/2e-4/3e-4/5e-4. Only LR changes relative to the prior dim256 grid. Prior completed points are retained as references and are not rerun.

Uses the exact frozen model/verifier source from the completed Cosine experiment (3132422), including verified epoch LR scheduling. No production model change. Healthy biggpu GPUs0/1/2/3 only; GPU4 forbidden; >=8000MiB free, max3 own and4 total processes per GPU, ten-second stagger. Independent outputs and exact replay/LR verification; no automatic retries or extra search.

Remote root `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_RunA_LROnly_20261209`. Status: launched at 2026-12-09 14:13:11 UTC in tmux `mm_run_a_lr_only_20261209`. Source hash is the same 3132422 model/verifier used by the completed grid; no new architecture or batch settings. The local launch_state.json is a historical snapshot; the remote state is authoritative.

Completed: all8 full-budget runs passed exact prediction replay and LR-schedule verification. [Results](../../results/dialogue_css_run_a_lr_only_20261209/README.md) include all new points and the prior dim256 grid.
