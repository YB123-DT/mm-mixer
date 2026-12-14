# O2 teacher checkpoints on IEMOCAP

Three full Session 1–4 CE teachers (seeds 0, 1, 42) each trained once for 100 epochs. At epochs 10, 20, 40, 60 and 100 replay all training dialogues in eval mode. The raw logits are stored on biggpu as logits{epoch}.pt. The mean of three softmax distributions at temperature 1 supervises each new student with KL only. All students use the same three seeds. Evaluate Session 5 only after training at epoch 100. No test-based checkpoint selection. The largest observed mean over five conditions is descriptive.

Training gap is the average individual top-two logit difference. Entropy is that of the averaged target, JS is its entropy minus mean individual entropy, both in nats. True probability is a fraction. Train accuracy and disagreement are percentages. Evaluation means and sample standard deviations are percentages, per-run metrics are fractions.

Server biggpu, /data2/yb/multimodalERC/O2_KDStage_20261214, tmux kdstageT and kdstageS, host GPUs 0,1,3 via UUID. Use the same archived code and base links as O2_KDFold_20261214 and the s0 environment. Run bash experiments/o2_seedkd/folds.sh teacher and record its exit status in teacher_exit, then bash experiments/o2_seedkd/stage_students.sh. Server logs teachers.log and students.log list assignments. Checkpoints, effective configs, hashes and caches remain on server.
