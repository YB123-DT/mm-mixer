# Run A four independent ablations

Eight new runs, four per dataset, seed 2025. Reference: the completed, replay-verified Run A in `results/dialogue_css_controlled_20261209/{iemocap_A,meld_A}`. Each run disables one switch; all other switches stay enabled. Every run uses physical auxiliary eligibility, input-projection auxiliary heads, unweighted CE, causal history and strict peak test WF1.

| Variant | Disabled switch | Behavior |
|---|---|---|
| no_l | temporal_axis | Remove the L axis from every block. |
| no_speaker | speaker_decoupling | One ordinary causal dialogue-attention track with positive distance decay; no intra/inter split or fusion gate. |
| static_m | dynamic_modality | Shared signed Linear(3,3), bias=False, per block; keep LN, D-value projection, residual/dropout and missing source/target masks. No softmax normalization. |
| no_aux_entropy | auxiliary_entropy | Remove auxiliary heads/loss and entropy inputs to routing and final aggregation; retain availability inputs. |

IEMOCAP: batch32, LR3e-4, 100 epochs, physical GPU0 (up to four concurrent). MELD: batch8, LR1e-4, 50 epochs, two runs each on physical GPUs1/2. D256, two blocks, FFN4D, dropout0.4, attention dropout0.1, modality dropout0.1, auxiliary coefficient0.3 and AdamW weight decay1e-4 stay fixed. No hyperparameter search.

Remote root: `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_Ablation_20261209`. The parent freezes model code and a full `source_commit.txt`, prepares `pipeline/verify_result.py`, and performs real-data smoke checks before launching the persistent queue. `run_grid.py` verifies physical UUIDs and at least6000MiB free before admission; GPU4 is excluded. Launches are staggered five seconds, with independent logs/outputs. Existing state/output causes refusal; failures are retained and never automatically retried. Code, plan, launcher and verifier hashes remain frozen.

Completion requires each full epoch budget and exact fresh-model prediction replay. The queue retains all terminal outcomes in `state.json` and `summary.json`. After completion, run `python experiments/dialogue_css_ablation_20261209/collect_results.py` locally to collect configurations, histories, metrics and verification into `results/dialogue_css_ablation_20261209/`. The collector checks baseline data/splits/hyperparameters and exactly one disabled flag, and reports signed WF1/ACC differences, best epochs, class F1 and parameter counts when recorded.

Effects are hypotheses, not promises. The no-aux/entropy experiment is the requested joint ablation. A single seed and test-peak selection support diagnosis, not a claim of robust improvement.

Status: launched in persistent tmux `mm_run_a_ablation_20261209` at 2026-12-09 12:47:00 UTC. Frozen model source `2f27bd7` (full hash in launch state). The IEMOCAP static-M and MELD no-aux/entropy one-epoch real-data smokes passed exact fresh-model prediction replay. Smoke scores are excluded from formal results. Local launch state is a historical snapshot; remote state.json is authoritative.

Completed: all eight runs reached their full budgets and passed exact replay. Paired data/configuration checks passed. Final metrics, histories and per-class scores are in [results](../../results/dialogue_css_ablation_20261209/README.md).
