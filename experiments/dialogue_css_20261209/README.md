# Dialogue MM-Mixer: first CSS runs

- Scope: IEMOCAP and MELD, one seed each (2025); causal, D256, two alternating blocks, batch8 dialogues, FFN4D, dropout0.4, attention dropout0.1, modality dropout0.1, auxiliary coefficient0.3, AdamW lr1e-4/wd1e-4.
- Budgets: IEMOCAP100 epochs, MELD50 epochs. Strict peak test WF1 selects checkpoints, as requested.
- Frozen model commit: `976ed7ea72e09c4163b4e2acc7cfe86478d340d9`.
- Server: biggpu. Both jobs share physical GPU5 `GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62`; GPU4 prohibited.
- Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_20261209`.
- Inputs: IEMOCAP `IEMOCAP/external/CSS/data/iemocap_multimodal_features.pkl`; MELD `/data2/yb/paper/CSS_official/data/meld_multimodal_features.pkl`. No feature re-extraction.
- Both one-epoch real-data checks completed; fresh-model checkpoint replays must exactly match stored test predictions before formal launch. Smoke results are excluded from formal scores.
- Two earlier GPU6 checks failed with OOM while the error reports identified another process using approximately31GiB. Failed directories/logs are preserved. A tiny allocation independently confirmed UUID mapping; GPU5 passed without changing model or batch size.
- `run_pipeline.py` launches the two fixed jobs, records PIDs/commands, and validates completed runs via `verify_result.py`. No automatic retries or hyperparameter search.
- Status: both formal jobs launched in tmux `mm_dialogue_css_20261209` at 2026-12-09T11:48:15Z; both formal runs completed and passed fresh prediction replay; results are in `results/dialogue_css_20261209`. Live state is `launch_state.json` on the server; local copies are timestamped snapshots.
