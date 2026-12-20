# Contrasting persistence and reversal in teacher training

The original exchange score x+h can be large while the current turn loses to the old label. With x=-2 and h=10 the exchange probability of the right assignment exceeds 0.999 while the current binary win probability is only 0.119. Run check.py from repo root with private archived probe predictions. Counts pool three models. These checks describe the original CE and KD models, not gradients during training.

For a same-speaker transition b to a, denote current margin x=z_i(a)-z_i(b) and old margin h=z_j(b)-z_j(a). Compare the observed ordered pair (b,a) to persistence (b,b) and reversal (a,b). Use product scores restricted to these three assignments. Normalizing gives loss

    L = log(1 + exp(-x) + exp(-x-h))
      = softplus(softplus(-h)-x).

The current gradient magnitude is sigmoid(softplus(-h)-x), at least sigmoid(-x), irrespective of the old margin. The old gradient magnitude is this quantity times sigmoid(-h). Unlike the original symmetric exchange, fixed class biases do not cancel throughout. The pair design is asymmetric and excludes (a,a), which would add exp(-h) and factor the loss into two independent binary terms. The loss can discourage persistence on transitions but does not supervise persistence on repeated labels except through ordinary CE.

Arm 1 adds 0.1 times the mean of this loss to each teacher's CE. Arm 3 removes reversal, leaving only current binary supervision against b. Both retain the same shifted turns, independent initialization and shuffles, no inference label input, and ordinary three-teacher probability mean with T=1 pure KL. No claim of first use of emotion shifts. SCoPE https://arxiv.org/abs/2607.20445 uses speaker priors; EII-SCL https://www.isca-archive.org/interspeech_2026/huang26p_interspeech.html uses inertia-based contrastive sample construction. This proposal instead changes the set of label assignments scored during teacher training.

Base 5cbf152. On biggpu host GPU 0 use a fresh sibling of O2_AssignInd1220. Run bash run.sh with objective.py present. See queue.log, hashes, env.txt and per-model plan.json. This run used O2_Transition1220, tmux Transition1220. Run decision.py iemocap with PYTHONPATH=code, CPU and s0 after verification. Arm 0 in this report is the independent original KD. See ../o2_assignment for the symmetric alternative. Exploratory Session 5 WF1 peaks, one teacher pool per condition. Advance only if WF1 beats both original and current-only rival supervision with improved shift accuracy over original.

All 12 training runs completed and reloaded. The original KD scored 73.352 WF1 / 54.309 shift accuracy. The three-assignment teacher gave 73.270 / 54.959 and the simpler persistence-only negative gave 73.376 / 55.528. Both improve shift accuracy at every seed relative to the original, but the simpler control wins on both means. Stop the three-assignment extension. The control has high seed dispersion, so its 0.024 WF1 gain is not evidence of a general improvement.
