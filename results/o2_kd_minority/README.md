# Exactly one correct teacher

CPU replay on biggpu in /data2/yb/multimodalERC/O2_KDMinority_20261214. Use the sibling paths and protocols in ../o2_kd_views, copy its four JSON files into reference/, and run python -m experiments.o2_seedkd.minority DATASET from the replay directory. All 24 checkpoint hashes and the previous subset sizes and student counts were checked.

Each subset uses full-input test labels to identify exactly one correct CE teacher. The test ensemble averages probabilities and does not supply training labels. Student counts refer to separately evaluated pure KD models. by_student_votes counts utterances correct for 0,1,2,3 students.

Remove each input across the dialogue at inference. winner_flips includes overlapping effects. winner_only_flip_axis counts failures exclusive to that deletion. The paired gap compares the winner's drop in true-minus-rival logit margin with the mean drop for the other teachers. Fix the rival to the strongest non-target class under mean full teacher logits. Seed medians are conditional on which teacher won. Selection on correctness, missing-input shift and logit scale can affect these measures. No causal or unique feature attribution is implied.
