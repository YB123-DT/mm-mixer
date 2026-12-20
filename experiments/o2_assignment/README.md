# Speaker-turn assignment supervision for distillation

For a training turn i and the previous turn j by the same speaker, retain only a=y_i different from b=y_j. Ask which of the two possible assignments of the unordered labels {a,b} belongs to the two turns. Conditional on these labels, the product of the model's two categorical probabilities gives the observed assignment probability

    p_i(a)p_j(b) / [p_i(a)p_j(b)+p_i(b)p_j(a)] = sigmoid(D)
    D = z_i(a)-z_i(b) + z_j(b)-z_j(a).

Each teacher minimizes mean CE plus 0.1 times mean softplus(-D) over eligible pairs in the minibatch. Average the three selected teacher probabilities for ordinary T=1 pure student KL. No previous label is fed to a model. Both teacher and student are forward causal downstream, with unchanged frozen features. The earlier turn receives gradients from the training pair. No added inference parameters.

The pair loss cancels any fixed class offsets. Its derivative on D is -sigmoid(-D). It couples the gradient of either turn to the evidence at its partner. It cannot determine absolute predictions. For example two log odds of 6 and 2 give a large D=4 even though both utterances are classified as a. Keep CE. This is a task-specific use of conditional logistic likelihood, not a new probability identity. Earlier paired rival work used two turns of the same class, non-target teacher scores and a student loss. Here the training labels differ, speaker order defines pairing and only teachers change.

Arm 1 uses real pairs. Arm 2 cyclically reassigns the previous endpoints within each ordered class pair per batch, preserving both endpoint multisets and label combinations. Singletons are unchanged. This is an offline training control only. The CPU audit independently checks previous speaker indices and padding; on a seeded pass 1597 of 1610 pairs change over 5810 turns. The trainer uses CUDA and a shared random stream, so the audit is illustrative of reassignment coverage.

Base d877878. On biggpu, copy run.sh and objective.py to /data2/yb/multimodalERC/O2_Assign1220 (fresh sibling of O2_JointPeak1219), run bash run.sh in tmux Assign1220. Host GPU 0, PIDs in queue.log. Archived harness joint_peak.py is identical to experiments/o2_context_rival/teacher_design/joint_peak.py. The wrapper changes objective, arm IDs and saves only best weights. Environment, hashes, curves and checkpoint verification stay on server. Run audit.py with PYTHONPATH=code and report.py with the s0 interpreter. Compare to synchronized J0 and original independently shuffled three-teacher KD in the archived peak.csv. IEMOCAP Sessions 1–4 train, 5 used to select each test WF1 peak over 100 epochs, exploratory only. Students share one pool per condition. For promotion require mean above both controls and original with at least two student seeds above original.

## Independent teacher order replication

The synchronized screen in scores.txt clears the mean criterion by only 0.074 points over original and loses two seeds against the permuted control. Check teacher-specific data orders before extending to another corpus. For a fresh sibling O2_AssignInd1220 on biggpu, copy independent.sh, cache.py and report.py. Run bash independent.sh (tmux AssignInd1220, GPU 0, queue.log), then run report.py. The script creates a separate process per teacher with its own seeded order, retaining the archived 100-epoch schedule. For independent runs the relevant control is original, not J0. Each condition reuses the same teachers across its three student fits. The intervention changes teacher training and can change selected epochs. No independent test claim or architecture modification.

## Decision check and MELD

Run decision.py iemocap from O2_AssignInd1220 with PYTHONPATH=code, CPU and s0. It reloads both sets of students and verifies WF1 against the archived peaks. For the original benchmark use saved predictions and assert labels. Turn groups are defined relative to the previous turn by the same speaker. Report accuracy separately for first, repeated and changed labels. These are exploratory post-hoc slices.

For MELD place meld.sh and objective.py in O2_AssignM1220 beside both previous experiments. Run bash meld.sh and then decision.py meld as above. Retain the 50-epoch archived MELD configuration, three independent shuffles per arm, teacher and student test WF1 peaks and the same coefficient as IEMOCAP. No student objective change. The scripts require private archives on biggpu.

## Decision

Independent real-pair student mean versus original is +0.147 pp on IEMOCAP and -0.040 on MELD. Versus cyclic reassignment it is +0.104 and +0.139, while shift accuracy is -0.407 and -0.033. This contradicts the proposed improvement on shifted turns. Keep the method as a tested candidate only. Scores are conditional on single teacher pools and test selection. No claim of statistical or literature priority.
