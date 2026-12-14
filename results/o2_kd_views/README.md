# O2 ensemble diagnostics

CPU inference on biggpu in /data2/yb/multimodalERC/O2_KDViews_20261214. From that directory run the following once per dataset (iemocap, meld, f1, f4) in separate processes with the archived code and checkpoints in sibling directories.

    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 /data2/yb/reproduction_envs/s0/bin/python -m experiments.o2_seedkd.views iemocap

IEMOCAP and MELD use exploratory test-selected checkpoints from O2_KDHigh_20261213. M3ED files 1 and 4 use validation-selected checkpoints from O2_M3ED_20261213. CE teachers and pure KD students use seeds 0, 1, 42 within each group. Students share one frozen teacher ensemble, T=1. Hashes and epochs follow teacher then student order.

- wf1 and acc are percentages on all valid test utterances. Ensemble averages probabilities. Gain is ensemble WF1 less mean single WF1.
- cka is centered linear CKA of the 768-dimensional classifier inputs. error_jaccard is intersection over union of error sets. Pair order is (0,1), (0,42), (1,42).
- oracle counts an utterance as correct if any of three models is correct. It uses labels and cannot be deployed. mixed counts utterances with one or two correct predictions.
- drop_tav is full WF1 less WF1 after removing T, A or V from all turns at inference. flip_tav is the corresponding percentage of changed predictions. Rows follow seed order. This intervention may be out of distribution.
- by_teacher_correct_count reports the change in correct predictions averaged across seeds for each teacher vote count. These are counts, not WF1 contributions.
