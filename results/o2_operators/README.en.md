# IEMOCAP M-axis transformations

Reuse the two-block O2 baseline with CSS inputs, seeds 0/1/42, 100 epochs, batch 32 dialogues, CE, cosine and LR 5e-4. All nine new runs passed strict replay. No MELD runs. Test peaks incur selection bias. The last ten epochs use the same test set.

[Code](../../experiments/o2_operators/README.md) · [Seeds](scores.csv) · [Prior work](paper_bank.json)

Per-edge rotations mix pairs of value channels (+1536 parameters). Kron adds a second Kronecker term with channel rank at most eight (+8204). Both are static linear transformations. See [RotatE](https://arxiv.org/abs/1902.10197) and [Compacter](https://arxiv.org/abs/2106.04647) for related mathematical constructions. Unlike grouped coefficients, these can mix channels. Novelty and gains remain unestablished.

Mean absolute angles by layer and seed span 0.16–0.29 degrees. Rotation matched all 1623 O2 peak predictions per seed, though disabling it changed 2/2/0 predictions. Kron differed from O2 on 4/3/2. Mean absolute paired WF1 differences over all epochs were 0.031 and 0.126 points. With four updates per epoch, O2 peaks occurred at 120/60/56 steps. Gradient checks and optimizer states confirm updates.

The follow-up angle10 increased only angle LR tenfold. Mean absolute angles reached 1.82–2.84 degrees. Disabling rotations changed 6/5/4 predictions and cost 0.144/0.121/0.130 points. This intervention differs from retraining. Seed 42 changed peak epoch from 14 to 33, confounding the 228 prediction differences across peak checkpoints. At the O2 peak epochs, paired changes were −0.020/−0.003/−0.113. At epoch 33 seed 42 gained 0.440. Retain O2.

ΔM gives the relative norm of the M update change at matched inputs per layer.

|Model|Peak WF1 0 / 1 / 42|Mean ± SD|Last 10|Final|ΔM % L1 / L2|
|---|---|---:|---:|---:|---:|
|O2|72.057 / 71.765 / 71.688|71.837 ± 0.194|68.560|68.436|—|
|rotation|72.057 / 71.765 / 71.688|71.837 ± 0.194|68.561|68.456|0.44 / 0.35|
|kron|72.113 / 71.644 / 71.695|71.817 ± 0.257|68.692|68.607|1.29 / 1.11|
|angle10|72.037 / 71.761 / 72.072|71.957 ± 0.170|68.575|68.514|5.21 / 4.28|
