# Teacher and student sensitivity to modality removal

Replay in biggpu O2_KDTransfer_20261214 using the s0 environment, archived code/ and base/ from O2_KDAsync_20261214, and the sibling runs referenced by axis_transfer.py. Launch with REPLAY=axis_transfer bash experiments/o2_seedkd/axis_time.sh (tmux kdcontrol, host GPUs 0,1,3). Copy four JSON reports here and run python experiments/o2_seedkd/transfer_summary.py at repository root.

All scores are WF1 percentage points. Drop is full minus the score after removing one input across the dialogue. Gap is train drop minus test drop. JSON drop refers to audio, drop_t and drop_v to text and vision. CSV includes all modalities. The teacher ensemble averages probabilities before scoring. Student means average three separately scored students trained on this common target. pct refers to the teacher's training progress. All students are evaluated at their final epoch. The test set was previously examined, so contrasts are exploratory.

These interventions can be out of distribution. A larger gap can also reflect different split composition, increasing training accuracy or reduced performance of retained inputs. It does not identify a unique causal mechanism. M3ED files 1 and 4 share utterances. Three student seeds per setting do not constitute independent teacher ensembles.
