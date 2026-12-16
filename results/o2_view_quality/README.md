# Four-view teacher audit

No training. Independently fitted CE teachers, common seed 42. All views compared on identical utterances per setting. IEMOCAP Session 5 and MELD test checkpoints were selected on test WF1, so these are exploratory, not independent validation. MELD train and dev were merged. M3ED uses validation (2,821 turns, same 126 dialogues for f1 and f4), also used to select epochs. No new model selection here.

|Corpus|View|NLL ↓|Binary Brier ↓|Conditional squared error ↓|Alternative hit % ↑|
|---|---|---:|---:|---:|---:|
|IEMOCAP|TAV|0.8893|0.2329|0.5145|67.25|
|IEMOCAP|TV|1.0502|0.2615|0.5285|67.43|
|IEMOCAP|AV|1.4048|0.3210|0.6185|61.81|
|IEMOCAP|TA|1.1048|0.2488|0.5775|65.14|
|MELD|TAV|1.0593|0.2891|—|—|
|MELD|TV|1.0556|0.3016|—|—|
|MELD|AV|1.4809|0.4705|—|—|
|MELD|TA|1.0575|0.2909|—|—|
|M3ED f1|TAV|1.4766|0.3474|0.7139|54.14|
|M3ED f1|TV|1.4567|0.3752|0.6931|53.60|
|M3ED f1|AV|1.5169|0.4146|0.7073|49.97|
|M3ED f1|TA|1.5799|0.3821|0.7210|51.88|
|M3ED f4|TAV|1.6790|0.3813|0.7106|52.77|
|M3ED f4|TV|1.4812|0.3740|0.7152|52.41|
|M3ED f4|AV|2.3084|0.4253|0.8424|45.21|
|M3ED f4|TA|2.0486|0.3988|0.7864|48.30|

NLL and binary Brier average -log p(y) and (1-p(y))² over all labels. They measure true-class probability quality, not calibration in isolation. For each example with an in-vocabulary alternative vote, remove the dataset class and renormalize both the vote counts and the prediction separately. Report the sum of squared differences averaged over turns, and the percentage whose leading alternative received any vote. These secondary endorsements need not be ranked second. IEMOCAP excludes ambiguous xxx annotations from this second analysis. Eligible turns are 1,139 and 1,679 for IEMOCAP and M3ED. No matched evaluation votes found for MELD. Do not replace them with teacher consensus.

[Metrics and checkpoint hashes](metrics.json) include NLL on that same subset and percentile intervals on differences from TAV, from 3,000 paired dialogue resamples (seed 42). No adjustment for multiple comparisons or teacher variation. M3ED f4 shows a descriptive split in winners, but the TAV advantage on alternatives is unresolved. A rank reversal alone would not establish that combining teachers helps.

On biggpu run [replay.py](../../experiments/o2_view_quality/replay.py) and a copy of experiments/o2_rival_support/human.py from /data2/yb/multimodalERC/O2_ViewQuality_20261216 using source ../O2_ThreeViews_20261215/env.sh then $py replay.py DATASET for iemocap, meld, f1, f4. CPU only. Keep the four private npz files outside Git in ../.o2_view_quality on the licensed host. Run python experiments/o2_view_quality/score.py from repository root. Only aggregate results are published.

## Four-view simplex check

[Weights and objective values](simplex.csv) use the same seed-42 audit samples and splits above. Fit one global nonnegative vector summing to one per corpus and loss. Columns follow TAV, TV, TA, AV. Compare with a separate fit restricted to TAV and TV. The gap is the convex first-order bound w·gradient − min(gradient). Both fits use the evaluation labels and describe in-sample optima only. Do not use these weights as training settings. M3ED f4 assigns TV 57.0% under NLL and 52.1% under binary Brier. MELD assigns 52.2% and 0% respectively.

Run `python experiments/o2_view_quality/simplex.py ../.o2_view_quality results/o2_view_quality/metrics.json` to reproduce the aggregate CSV.
