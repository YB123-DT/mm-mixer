# IEMOCAP confidence trajectories

Compare soft labels generated on 5,810 training utterances (sessions 1–4). Teachers share seeds 0, 1 and 42. Students use full TAV inputs, training targets at temperature 1 with pure KL, 100 epochs, and fixed final testing on session 5. The earlier choice of epoch 20 followed exploratory comparisons on this test set.

- direct20 takes each utterance's true probability from epoch 20, with conditional non-target probabilities from epoch 100.
- rank20 uses the identical within-class distribution of epoch 20 true probabilities. Assignment follows the within-class ranking of epoch 100 true probabilities (low to high). Non-target proportions are again from epoch 100. Both use training labels. Neither uses deletion predictions to generate targets.
- difficulty is the archived massTV-based control. Its targets are read after both new banks have been saved, for comparison only.

In audit.json, ranking uses float64 softmax recomputed from stored logits for Spearman correlations. Class-relative ranks are within-class percentile ranks pooled across classes. Trajectories are quintiles based on epoch 20 class-relative ranks, hardest first. Saturation counts float32 true probabilities exactly equal to one. The versus20 and versusDifficulty entries compare actual cached float32 targets. JS uses natural logs and TV denotes total variation. Result scores are WF1 points. Gap is the difference between training and test WF1 drops after zeroing audio across a dialogue, an exploratory sensitivity measure.

Server biggpu, O2_KDTimeRank_20261214, tmux kdtime, s0 Python, host GPUs 0,1,3 via UUID. Run bash experiments/o2_seedkd/time_rank.sh from a fresh sibling of O2_KDStage_20261214 and O2_KDMassControls_20261214 with the original base and code links. Effective configs, hashes, soft labels, logs and checkpoints remain on the server.
