# O2 teacher modality sensitivity

Frozen CE teachers (seeds 0, 1, 42), no student training. IEMOCAP Session 5 and MELD (train + dev merged) use archived test-selected checkpoints, so the results are exploratory. M3ED f1–f4 use validation-selected checkpoints and share dialogues.

On biggpu, O2_Redundancy_20261215 holds private predictions from replay.py using O2_KDHigh_20261213 and O2_M3ED_20261213. Run measure.py and minority.py there to regenerate these tables.

- similarity.csv measures each teacher's JS divergence from its full prediction after separately masking T, A and V throughout the dialogue. Cosine compares the three-component vectors. It measures relative sensitivity, ignoring magnitude and direction of class changes. Matched comparisons restrict to unanimous votes, stratify by true class, mean confidence decile-width bin and teacher disagreement quintile, weighting by the smaller group count.
- weighting.csv compares probability averaging with normalized inverse weights 1/(1 + sum of cosines with the other teachers). Undefined vectors trigger equal weights. Mean TV is half the L1 change in probability, in [0,1]. WF1 is on a 0–100 scale. Labels enter evaluation only. No previously missed all-teacher-wrong test case was fixed in any setting.
- minority.csv checks whether choosing the least similar teacher works across all 2–1 votes. IEMOCAP has 160 correct versus 175 with probability averaging across 344 splits.

These interventions cannot establish causal modality attribution or student performance.

## Shared interference audit

Run interference.py beside measure.py on the same archives. A deletion zeros one stream for the whole dialogue, including history. The label-dependent analyses are diagnostic only.

- interference.csv counts utterances for which at least one common deletion satisfies the event for all three seeds. T/A/V columns overlap. Wrong means all wrong, same_wrong additionally requires an identical prediction. Gain is the change in gold probability after deletion. The null is the exact expected union count under independent teacher permutations within the group and true class, preserving within-teacher overlap. This descriptive comparison does not adjust for dialogue or difficulty.
- transfer.csv rotates the selector seed. Keep utterances where the selector has at least one deletion increasing gold probability by 0.05 or more. On that same subset choose maximum JS, maximum gold gain, or maximum JS times positive gain. Count fixes and losses across the two remaining teacher predictions. These are label-informed counterfactual comparisons, not classification scores. A per-utterance choice from whole-dialogue replays does not simulate training with individual utterances masked.
