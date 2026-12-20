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
