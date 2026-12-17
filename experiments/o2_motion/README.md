# Speaker-relative competition distillation

For each training turn t with previous same-speaker turn s, choose y from the current annotation and c from the largest non-y mean teacher probability at t. Hold this pair fixed across both turns. For teacher k define

    d_k = log(p_kt(y)/p_kt(c)) - log(p_ks(y)/p_ks(c))
    u = mean_k sigmoid(d_k)

Use probabilities floored at 1e-8. Train the student with the original mean-probability KL plus 0.2 times binary cross entropy between u and the sigmoid of the corresponding difference of student logit margins. Average this term over valid pairs. Both student turns receive gradients. No previous label, extra prediction head or inference-time teacher is needed.

The difference cancels any constant additive class bias in each teacher's logits across a speaker's two turns. Mean soft targets alone cannot reconstruct u in general. check.py tests this by reassigning teacher identities at only one endpoint while preserving both turn means. This checks information content, not task utility.

## Pilot

biggpu GPU 3, PID 1299449, /data2/yb/multimodalERC/O2_Motion_1217. Use the frozen code and base from ../O2_KDHigh_20261213/iemocap, kd.py from experiments/o2_seedkd, iemocap.pt and json from T1_A1 and iemocap.bank from ../O2_E_20261214/iemocap. Run bash run.sh in an empty prepared directory and then python summary.py. Per-seed logs, hashes, environment.txt and runs/*/config.json are retained there. Extended check.py ran as check_final.py after launch. This pilot follows the existing exploratory test-peak convention and cannot estimate independent held-out improvement.
