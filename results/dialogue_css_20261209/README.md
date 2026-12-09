# Dialogue MM-Mixer: first CSS runs

Both runs completed and passed fresh-model prediction replay. Seed2025, batch8, lr1e-4, two causal dialogue blocks; native CSS features. Checkpoint selection is strict peak test WF1.

| Dataset | Epochs completed | Selected epoch | WF1 | ACC | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| IEMOCAP | 100 | 13 | 69.3828 | 69.2545 | 67.9931 |
| MELD | 50 | 6 | 65.8512 | 66.2069 | 50.5112 |

Metrics are percentages. These are single-seed results, not three-seed averages. Configurations, histories and verification records are in the dataset subdirectories. Weights remain on biggpu under `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_20261209/formal/`.
