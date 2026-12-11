# Two-block L/M order controls

Completed: 18 fresh formal runs (1350 epochs), six actual-feature train/reload probes, eight order/capacity/FLOP checks, and six exact reused-O0 replays. Full per-seed/per-class report: `results/dialogue_css_block_order_20261211/README.md`. Default stays O0.

Repository audit found no prior O0/O1/O2/O3 order ablation. Original model uses reverse=i%2==1. Fix original causal F1-linear M4 recipe; compare O0=LMD/MLD (reuse existing six verified references), O1=LMD/LMD, O2=MLD/MLD, O3=MLD/LMD. Both datasets, seeds0/1/42: 18 fresh runs,1350 formal epochs. No tuning or new modules. Original exploratory Test-WF1 checkpoint selection is retained and labeled.

Implementation: add an explicit block_order config/CLI, defaultO0 preserves original behavior, state keys, initial weights and RNG consumption. Only the two reverse flags differ. Non-default controls require exactly two layers. M-first order rejects incompatible first-L auxiliary context; current M4 has no auxiliary heads/entropy, projection auxiliary policy and static signedM.

Before training: verify four actual hook traces, identical parameters and initialization, matching matrix FLOP counts, finite gradients, masks and causality; full-Test O0 replay of both dataset checkpoints; two-epoch real-data train/reload checks for every order/dataset. Keep original output directories immutable. Serverbiggpu only, healthy UUID whitelist excludinghostGPU4; frozen snapshot code/config/source commit; persistent queue with independent logs/checkpoints. Report every seed and paired Oi−O0 deltas, not only favorable variants.
