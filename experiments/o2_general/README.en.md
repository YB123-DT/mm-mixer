# Held-session IEMOCAP evaluation

[Sources](paper_bank.json) · [Results](../../results/o2_general/README.en.md)

We test whether the added path overfits and whether fixed feature groups limit fusion. Hold out each of Ses01–04 in turn and train on the other three with frozen CSS features. Exclude Ses05 from screening. Use seeds 0, 1 and 42, batch size 32 dialogues, CE and a 100-epoch cosine schedule starting at 5e-4. Advance only if both the mean epoch-20 and mean peak validation WF1 beat O2 and at least three sessions improve at epoch 20. For any qualifying model, train on all 120 dialogues with the same cosine horizon and evaluate Ses05 only at epoch 20. Prior work has already inspected this test set.

- baseline is O2. shuffle adds four 192→256→192 MLPs in each M axis with interleaved channels in block two.
- drop samples a separate 50% mask for each dialogue and block. Kept branches are scaled by two. Inspired by [Stochastic Depth](https://arxiv.org/abs/1603.09382), this implementation computes the path before masking. A separate random stream preserves the original dropout draws. The extra RNG is not checkpointed for resumption.
- tokens uses input-dependent aggregation inspired by [TokenLearner](https://arxiv.org/abs/2106.11297). Split each modality into four 64-dimensional views. Compute Pᵢⱼ = softmaxⱼ(⟨aᵢⱼ,xⱼ⟩/8 + 2·I[i=j]). Read with P, run four cross-modal MLPs, then write back with its transpose. The selector is initialized to zero, giving a nonidentity diagonal preference. Disabling selection removes both adaptive and fixed smoothing.
- Frozen all probes remove the additional path at the validation peak. This measures model dependence.

## Execution

Use biggpu at /data2/yb/multimodalERC/MM_Mixer_O2General_20261212 with /data2/yb/reproduction_envs/s0/bin/python and parent dacec24. Stage the scripts and plan.json alongside ../o2_wide/stage.py and ../o2_axes/prepare.py in a fresh directory with access to prepare.base. Run python setup_cv.py, CUDA_VISIBLE_DEVICES="" python check.py, then nohup python -u launch.py >jobs.txt 2>&1 </dev/null & after checking the GPU inventory. The launcher uses verified host devices 2 and 3. PID 3733710, logs in logs. Sync compact records and run python experiments/o2_general/report.py from repository root.
