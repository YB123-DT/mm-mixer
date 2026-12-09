# CSS author MELD fixed-weight inference

Evaluates the author original bidirectional checkpoint seed10068 epoch81 under seven raw-input combinations, with the final fused classifier and all2610 test utterances retained. No retraining or model modification. Uses physical GPU7 only on biggpu. The missing historical causal checkpoint is not substituted silently: this author weight reproduces67.35 WF1/68.31 ACC and is labeled separately. See [results](../../results/css_meld_input_removal_20261209/README.md).
