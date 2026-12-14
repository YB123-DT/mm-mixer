# Audio deletion and true-class probability controls

IEMOCAP sessions 1–4 for training, session 5 for final evaluation, seeds 0, 1, 42. All teachers and students at epoch 100. Students always receive the original multimodal inputs and use pure KL at unit temperature. The controls use training labels to construct targets. No test labels enter target generation.

- kd100 reuses the late baseline from O2_KDStage_20261214.
- mixTV averages the full and audio-deleted distributions equally, each averaged across three teachers.
- massTV copies each mixTV true-class probability, then allocates remaining mass according to the full teacher's conditional non-target probabilities.
- shuffleTV permutes those true-class probabilities within each training class (one fixed permutation, seed 2025) while retaining the original utterance's conditional non-target probabilities. This exploratory control was added after seeing mixTV and massTV. It preserves the per-class probability distribution but changes the association with specific utterances.

All results are WF1 percentage points. Gap equals training drop minus test drop when removing audio across the dialogue. A smaller gap does not alone establish improved generalization. Deletion may induce distribution shift. True-class controls cannot separate audio-specific effects from changes in confidence related to general difficulty.

Reproduce with bash experiments/o2_seedkd/attenuate.sh in a fresh sibling of O2_KDStage_20261214 with the same code and base links. On biggpu, O2_KDAttenuate_20261214 holds hashes, targets, configs, logs, final weights. Original run kdatt and extension kdshuffle used GPUs 0,1,3 by UUID. The combined launcher includes both runs. All references are reloaded in the final report.
