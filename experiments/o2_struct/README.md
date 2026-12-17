# O2 dialogue structure transfer

biggpu /data2/yb/multimodalERC/O2_Struct_1217. No teacher retraining. Three archived CE teachers and three KL students with seeds 0, 1, 42. CPU inference with PYTHONPATH=../O2_KDViews_20261214 and /data2/yb/reproduction_envs/s0/bin/python probe.py DATASET (iemocap, meld, f4). Split-specific CSVs use the three Pearson pairs 0–1, 0–42 and 1–42. English test data were involved in checkpoint selection. M3ED uses validation selection. These are exploratory comparisons.

## Measurements

* geometry uses the cosine Gram of the 768-vector immediately before the classifier. Pool all strictly lower-triangular within-dialogue entries, so longer dialogues contribute more. For partial correlations regress each teacher's vector on an intercept and all three probability dot-product vectors (six classes for IEMOCAP, seven otherwise). geometry_extra adds speaker match and log lag. variance is mean remaining variance fraction. global_pairs.py independently covers all off-diagonal training pairs including cross-dialogue, via trace identities.
* S and O give observed mean-head attention for same and other speakers per block (0,1). Use valid keys only, requiring at least two options per row. Same-speaker includes self. For _lag residuals remove count terms, lag terms, self indicator and the three teachers' decay-only attention maps computed with the actual masks. Gate uses sigmoid only where both branches have valid keys; control for slot and log candidate counts. Correlations pool slots. No forced gate values. High residual correlation only rules out these linear explanations. Shared inputs can also induce it.
* Screening rule before evaluation: mean residual r at least .70 across training and evaluation sets in all three datasets. Only geometry advanced.

## Student

Run bash run.sh in the isolated directory with the same sibling archives. English students ran on GPU 2 (job 1477975). GPU 6 failed at CUDA initialization for M3ED before training. Failed directories retained in failed_gpu6. Retry job 1480164 on GPU 5 with retry.sh. Do not repeat both sets of jobs. Cluster environment, hashes, logs and caches stay on the host. Verify run counts with scores.py; a shell exit alone is not sufficient.

T=1 pure forward KL plus coefficient 1 times MSE of student cosine Gram versus the average of three frozen cosine Grams, over valid within-dialogue pairs (j<i). This trains on the whole relation, not the regression residual. No feature head or new inference path. Student features include training dropout. Teacher cache probabilities checked against original targets. Fit.py checks a single valid pair, padding gradients and empty masks. No coefficient tuning. English results use archived CSS-style test peaks, M3ED uses validation-selected test scores.
