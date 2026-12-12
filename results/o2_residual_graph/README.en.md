# IEMOCAP M-axis message replacements

Frozen CSS features, O2 order, two layers, width 256, 32 dialogues per batch, LR 5e-4, cosine, dropout 0.5, modality dropout 0.1 and unweighted CE. Seeds 0, 1 and 42 each ran 100 epochs. All variants have 2,608,258 parameters. [O2](../dialogue_css_block_order_20261211/README.md) is reused. Test-selected peaks are exploratory. Fixed last-ten and final scores use the same test set. No MELD experiments.

[Code and formulas](../../experiments/o2_residual_graph/README.md) · [Per-seed scores](scores.csv) · [Prior work](paper_bank.json)

- loo transmits only the per-turn ridge residual against the other slots, preserving self values. Unlike [AO-FL Eq. 12](https://arxiv.org/pdf/2511.22447), this uses no explicit shared or private branches. It can be expressed as input-dependent mixing.
- graph preserves the available-slot mean and soft-thresholds deviations at 0.25 times the RMS of available values for outgoing edges. Self values are intact and missing slots stay masked. [SDR-GNN](https://doi.org/10.1016/j.knosys.2024.112825) covers spectral aggregation in ERC and [graph wavelets](https://arxiv.org/abs/2108.01660) already use soft thresholding. This complete graph has only one nonconstant frequency band. The possible distinction is where shrinkage is applied. Priority is unverified.
- first applies graph only in layer one. In frozen two-layer graph models, restoring original layer-one messages changed WF1 by −0.390, −0.194 and −0.162. Restoring layer two changed it by +0.126, −0.114 and −0.163. This motivated the exploratory first retraining. The final column reports mean change when restoring all messages without retraining.

|Model|Peak WF1 0 / 1 / 42|Mean ± SD|Last 10|Final|Restore Δ|
|---|---|---:|---:|---:|---:|
|O2|72.057 / 71.765 / 71.688|71.837 ± 0.194|68.560|68.436|—|
|loo|71.989 / 71.125 / 71.684|71.599 ± 0.438|68.387|68.369|−0.018|
|graph|72.430 / 71.228 / 72.084|71.914 ± 0.619|68.603|68.569|−0.298|
|first|71.842 / 71.406 / 71.483|71.577 ± 0.233|68.421|68.393|−0.100|
