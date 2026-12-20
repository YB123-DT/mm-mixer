# Can one teacher replace three?

On biggpu in /data2/yb/multimodalERC/O2_SingleMatrix1220, run.sh uses the archived O2 KD driver and teacher caches. Base commit 69e7aca. Each teacher supplies T=1 probabilities for pure KD. Student seeds 0, 1, 42. Reuse the six teacher-0 students and six mean3 reference runs. The 24 new jobs are listed in jobs.txt (host GPU, dataset, teacher seed, student seed, PID). matrix.py checks that the three source teachers reproduce the original mean target. summary.py verifies complete histories and peak metrics. IEMOCAP 100 epochs, MELD 50. Test-selected peaks are exploratory.

| Student WF1 | IEMOCAP | MELD |
|---|---:|---:|
| Five singleton teachers, averaged over 15 students |72.46|66.40|
| Best singleton by student mean (post hoc) |72.77 (43)|66.52 (1)|
| Mean of teachers 0, 1, 42 distilled into one student |73.35|66.66|

See scores.csv for all seeds. paired.py resamples whole dialogues 3,000 times with paired indices, recomputes weighted F1, then averages across fixed runs. Mean3 minus the average student from the same three teachers used individually is +1.04 [0.41,1.73] and +0.225 [-0.16,0.62]. Excluding seed 1 from the singleton reference alone still leaves +0.857 on IEMOCAP. Intervals against the post hoc best singleton span zero on both datasets. These descriptive intervals omit training and selection uncertainty. Only one triple was evaluated here.

## Training-only surrogate check

Run probe.py per dataset then analyze.py on the .probe outputs. Approximate teacher diversity with a ridge-smoothed class residual perturbation on normalized frozen features. Compare dialogue signs against independent utterance signs and entropy-matched scalar temperature. Average 12 antithetic pairs. The other four teachers provide a diagnostic reference only. At scale 0.5, dialogue KL versus temperature is 0.1352 versus 0.1308 on IEMOCAP and 0.0217 versus 0.0201 on MELD. No consistent advantage, so no student run for this variant. This measures proximity to other teachers, not student accuracy.

A distinct follow-up would estimate a signed change in rival probabilities when excluding each training dialogue from a fitted readout, controlling for randomly removed equal-sized groups. Frozen backbone exposure remains, so this is a readout diagnostic only.

## Slot evidence and disagreement

Run disagreement.py with each dataset name in the archived biggpu directory, then evaluate.py and direct.py. Only training dialogues enter this analysis. For each focal teacher the other four define JS disagreement and their mean defines the correction target. The focal teacher is excluded from JS. The five folds hold out whole dialogues for the diagnostic regressors only. O2 saw these dialogues in training.

disagreement.txt columns repeat three metrics for output features, output plus slot features, and their difference. Metrics are Spearman correlation with JS, AUROC for the top JS quintile, and fractional reduction in squared distance to the other four teachers' mean compared with the uncorrected prediction. Output inputs include the gold label, probability vector, confidence, entropy, gap and logit standard deviation. Slots are post-mixing classifier contributions, not isolated modalities. Regressors use other teachers as supervision. Added features improve all three diagnostics for all five focal teachers on both datasets. The five pools overlap.

Direct check without teacher supervision: for slot logits s_m, average softmax(log p + s_m - mean_m s_m) over three slots. Compare with temperature scaling at the same mean entropy. Distance decreases versus raw probabilities in 5/5 IEMOCAP and only 2/5 MELD runs. This direct formula fails the consistency check. No student scores are inferred.

## Can slot covariance substitute for seed covariance?

Run covariance.py on the same training caches. Reference is sample covariance of probability vectors from the four other seeds. For focal probabilities p use J = diag(p) - ppᵀ as a probability-only proxy. Under small additive logit perturbations with covariance S, the first-order probability covariance is J S J. We test S = identity (iso), empirical covariance across the three classifier slots (slot), and a shuffled utterance control. Exact uses softmax on each centered slot perturbation. Numeric rows interpolate J toward slot at matched Frobenius norm.

Columns are trace Spearman, matrix cosine, agreement on the unordered class pair with largest variance of probability difference, and the latter two metrics on the top quintile by reference trace. Rows average five overlapping seed panels. Direct slot estimates lose to J on both datasets. A 10% blend changes average cosine by less than .002 in either dataset. This is a diagnostic on teacher training examples, with no student training or WF1 claim. The slot covariance has rank at most two and measures within-model differences, not directly variation across trained models.

## Direction transfer

Run correction.py and parts.py in the same cache directory. Each focal teacher is scored against the mean of the other four on training dialogues. Source teacher is the next seed cyclically. Cross uses the other corpus. Within uses three grouped dialogue folds and removes the focal teacher from the source reference. One pairing schedule only. The underlying O2 models have seen their training dialogues.

correction.txt mean rows are scalar temperature, output-only regression, plus gold-label features, plus slot features. Columns are relative squared-error reduction versus unmodified probabilities and balanced sign accuracy on changes of at least .01 for gold and strongest non-gold respectively. Individual runs flatten the transpose. No consistent transfer. These supervised probes are diagnostics, not single-teacher training methods.

parts.txt gives mean gold probability, signed and absolute mean gold correction, fraction above threshold and error reductions for two oracle replacements (gold mass or rival conditional). KL rows give the exact chain-rule shares of KL(other four mean || focal) for binary gold mass and conditional rivals. Mean binary shares 90.39% and 52.56% across seeds. These fractions do not measure student performance gains.
