# O2 initialization controls

Exploratory IEMOCAP Ses05 Test Peak, LR 0.0003, original causally masked O2, 100 epochs. Compare against each recipient's own control. Epochs 20–30 are a secondary diagnostic. Run tags are recipient-donor-part. Donors supply random initial parameters only. Recipient initialization, batch order and GPU RNG are otherwise held fixed. Controls use part 0. The other six parts cover all tensors whose initial values differ between these seeds.

1. Three input projections
2. Two signed 3 by 3 modality matrices
3. Two value projections
4. Temporal QKV, intra/inter outputs and gates
5. FFNs
6. Final classifier

For each part, run all six ordered transplants among 0, 1 and 42. Mean absolute paired peak change measures sensitivity. From0 averages donation to seeds 1 and 42. Replace0 averages the converse. These are conditional effects with overlapping runs, not independent estimates of explained variance.

Additional trials use both M matrices with the same policy in each run. 7 is identity. 8 uses diagonal 1 with off-diagonal magnitudes 0.1 and original signs. 9 starts the entire signed matrix at zero, so the residual branch starts off. 10 uses independent orthogonal matrices scaled by 1/sqrt(3) to match expected squared Frobenius norm of the default uniform initialization. All entries remain trainable. Policies differ in scale as well as structure.

On biggpu create two fresh siblings of MM_Mixer_O2KDTune_20261213. In each copy setup_swap.py, run.py, ../o2_axes/prepare.py and ../o2_seed_split/launch.py. For the first copy swap.py, start.py and check.py. Run python setup_swap.py, CUDA_VISIBLE_DEVICES="" python check.py and python -u start.py. For the second copy policy.py as swap.py, plus policies.py and check_policy.py. Run python setup_swap.py, CUDA_VISIBLE_DEVICES="" python check_policy.py and python -u policies.py. Use the s0 environment. From the repository root regenerate all tables with python experiments/o2_init_swap/report.py.

For the additional seeds 43–45, use the scripts inside confirm/ in place of run.py and policy.py, again copying policy.py to swap.py. Use the same setup and check_policy.py, then python -u confirm.py. The seed 0 template is reused with seed overridden. No new test split. This checks variability across additional training seeds only.
