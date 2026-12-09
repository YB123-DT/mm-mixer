# IEMOCAP: batch16 and batch32

| Dialogue batch | Learning rates |
|---|---|
| 16 | 3e-5, 1e-4, 3e-4 |
| 32 | 3e-5, 5e-5, 1e-4, 2e-4, 3e-4 |

Eight fixed runs, seed2025, 100epochs each, same frozen two-layer causal model (`976ed7e`) and all other hyperparameters unchanged. Keep the requested strict test-WF1 selection. Batch16/32 imply 8/4 optimizer steps per epoch on 120 training dialogues. Existing batch8/lr1e-4 result is a reference, not a newly selected configuration.

Server biggpu, physicalGPU5 `GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62`, never GPU4; at most five jobs, each admitted only with at least6000MiB free. Frozen code remains at `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_20261209/code`.

Remote root `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_B16B32_20261209`; live status `state.json`. Reuses `../dialogue_css_tune_20261209/run_tuning.py` and `../dialogue_css_20261209/verify_result.py`. Fresh-model prediction replay is required for completion. The earlier five batch4/8 runs were stopped on scope change, with partial artifacts preserved and excluded from full-budget comparisons.

Batch32 real-data one-batch forward/backward/update passed with shape [32,110,1024], 1618 valid utterances and peak allocated memory1522.98MiB. This is not a scored run. Formal queue launched in tmux `mm_dialogue_b16b32_20261209`; five live training processes were verified on GPU5, with three configurations queued. `launch_state.json` is a status snapshot, not final results.

Completed: 8/8 full-budget runs, all fresh prediction replays exact. Results: `results/dialogue_css_b16_b32_20261209/`.
