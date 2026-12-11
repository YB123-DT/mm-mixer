# F1-linear stacking depth: O0 versus O2

Completed:24 formal runs (1800epochs),8 actual-feature train/reload probes,12 depth/order capacity/FLOP/gradient checks and12 exact depth2 checkpoint replays. Full individual-seed and class results are in `results/dialogue_css_depth_20261211/README.md`. Default remains O0,2layers.

User confirmed increasing depth to3/4. Keep current O0 alternating order and O2 all-MLD. Reuse twelve existing two-layer runs (six O0 M4 references + six O2 controls). New matrix: O0/O2 x layers3/4 x IEMOCAP/MELD x seeds0/1/42 =24 formal runs,1800epochs. Do not add width/LR/dropout search. Older RunA capacity results are not current F1-linear and are not reused as this baseline.

O0 depth3=LMD/MLD/LMD; depth4=LMD/MLD/LMD/MLD. O2 repeats MLD for every layer. Dim256,FFN4D and all other recipes/budgets/data/splits frozen. Existing historical exploratory Test-WF1 selection retained; new results not treated as independent-Dev confirmation. Default remains O0,2layers.

Before launch: test exact order traces, same-depth O0/O2 state initialization/RNG and parameters/FLOPs, mask/gradient/causality, source compatibility for existing2-layer O0/O2, and eight real-data two-epoch train/replay probes. Added layers must have finite gradients and update. Record new parameter/FLOP counts since depth increases capacity. Compare same-seed depth3/4 against the same order at depth2; cross-order comparisons within the same depth also reported.

Serverbiggpu, no hostGPU4. New root MM_Mixer_DialogueCSS_Depth_20261211, frozen source/config, persistent healthy-GPU queue and separate outputs. No cross-server migration or overwriting prior checkpoints. Report every completed/failed run; do not pick the best seed.
