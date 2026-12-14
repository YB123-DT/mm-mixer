# IEMOCAP true-class probability controls

Sessions 1–4 train, session 5 test. The same three O2 teachers and student seeds (0/1/42) as o2_kd_attenuate. All students use full inputs and pure KL at unit temperature, evaluated at epoch 100. Targets use train data only.

- massTA and massAV use epoch 100 and replace the true-class probability with the average of full and vision-deleted or text-deleted probabilities. earlyTV uses epoch 20 and audio deletion. Each preserves the respective full teacher's conditional non-target distribution. Compare earlyTV to kd20, not just kd100.
- temp uses a single teacher temperature before averaging, chosen by bisection to match the training mean true probability of massTV. It does not match entropy.
- difficulty sorts examples within train class by full teacher true-class confidence and assigns sorted massTV true probabilities in the same order. This rank control retains the massTV class histograms and full teacher conditional non-target probabilities. It requires the massTV histogram, so it is not an audio-free deployment alternative.

Compare result.json with ../o2_kd_attenuate/result.json and ../o2_kd_transfer/iemocap.json. Scores are WF1 points. Gap is train minus test loss of WF1 upon removing audio across the dialogue. Report all conditions. These exploratory contrasts do not isolate causality or establish generalization to other speakers.

On biggpu from a fresh sibling of O2_KDStage_20261214 and O2_KDAttenuate_20261214 with the same code and base links, run bash experiments/o2_seedkd/mass_controls.sh. Actual directory O2_KDMassControls_20261214, tmux kdmass, GPUs 0,1,3 by UUID. Logs, hashes, exact configs, targets and weights remain on the server.
