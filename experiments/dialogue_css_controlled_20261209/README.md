# Controlled auxiliary mask/context comparison

Six independent runs, seed 2025, native CSS features, causal, unweighted CE, strict peak test WF1. IEMOCAP uses batch 32, LR 3e-4, 100 epochs; MELD uses batch 8, LR 1e-4, 50 epochs. Other model and optimization settings stay fixed (D=256, two blocks, FFN ratio 4, dropout 0.4, auxiliary coefficient 0.3, AdamW weight decay 1e-4).

| Variant | Auxiliary eligibility | Auxiliary head input |
|---|---|---|
| baseline | Main modality-dropout mask | Input projection |
| A | Physical availability mask | Input projection |
| B | Physical availability mask | First unimodal L-axis output |

Baseline→A changes only auxiliary masking; A→B changes only head placement. Benefits are hypotheses, not guaranteed outcomes. Routing already retains its diagonal in both original and corrected code; an ACC/WF1 ordering alone does not establish a bug.

- Server: biggpu. IEMOCAP on physical GPU 0; MELD on physical GPU 1. Full UUIDs are verified before launch; GPU 4 is forbidden. Up to three processes per GPU, at least 6,000 MiB free before admission, one launch per five seconds.
- Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_Controlled_20261209`. Frozen code and `source_commit.txt` preserve the source version; source, verifier and plan hashes are checked throughout.
- Launch: `python -u pipeline/run_grid.py --plan pipeline/plan.json` in a persistent tmux session. The parent prepares directories, source marker, verifier and real-data smoke checks first.
- `state.json` records commands, environments, PIDs and states. Independent `runs/` and `logs/` directories never overwrite prior experiments. Existing state or outputs cause refusal; no automatic retries.
- Completion requires the full budget and exact fresh-model prediction replay through `pipeline/verify_result.py`. `summary.json` is written only after all six jobs reach terminal states; it preserves failed runs alongside completed metrics and configurations.

Status: launched in tmux `mm_controlled_20261209` at 2026-12-09 12:31:28 UTC after both one-epoch real-data checks and exact fresh-model replay. Frozen source: `89a491d` (full hash in launch state). Both smoke runs use no class weights; their scores are excluded from formal results. All six formal runs have completed their full budgets and passed fresh-model replay. Final metrics, histories, configurations and weighted-IEMOCAP reference are in [results](../../results/dialogue_css_controlled_20261209/README.md). Recollect with `python experiments/dialogue_css_controlled_20261209/collect_results.py`.
