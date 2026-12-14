# Candidate emotion distillation for O2

[中文](README.zh.md) · [Candidate results](../../results/o2_candidate/summary.csv) · [Rank correction](../../results/o2_rival/README.md)

Exploratory three-seed mean test-peak WF1 on IEMOCAP / MELD was 73.35 / 66.66 for the full probability mean K1 and 73.34 / 66.29 for K3, which retains the true class and strongest rival and spreads the tail uniformly. At identical per-example entropy, assigning all remaining mass to the strongest rival (K4) gave 73.11 / 66.40 versus 70.58 / 65.90 for a random rival (K5). Rival identity matters. The ensemble rival need not be unanimous.

## Evidence and limits

1. [Agree to Disagree, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/91c77393975889bd08f301c9e13a44b7-Paper.pdf). Proposition 1 establishes linearity of cross-entropy in teacher probabilities. Averaging forward KL terms adds a student-independent constant to KD from the mean. Eq. 15 selects a capped convex teacher mixture closest to the student's predictions per batch. Table 2 reports CIFAR-100 accuracy of 74.39 for AVER and 74.88 for AE-KD with five ResNet56 teachers and a matching student. Student bias may weaken corrections.
2. [DeepKD, 2025 preprint](https://arxiv.org/pdf/2505.15133). Section 3 and Algorithm 2 gradually expose more classes. The standalone dynamic mask includes the target in Table 6, raising CIFAR-100 KD accuracy from 73.33 to 74.89. The full method also separates momentum. Six or seven emotions leave less room for filtering.
3. [TelME, NAACL 2024](https://aclanthology.org/2024.naacl-long.5/). Pearson correlations transfer inter-class and inter-example relations from text to weaker modalities in conversational emotion recognition. This does not test pooling three identical architectures.
4. [RLD, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Sun_Knowledge_Distillation_with_Refined_Logits_ICCV_2025_paper.pdf). Label-guided logit refinement preserves class relations. Our probability projection studies a related question with a different algorithm.
5. [Nam et al., ICML 2022](https://proceedings.mlr.press/v162/nam22a.html). Subnetwork weight averaging and input perturbations require additional training changes. Prioritize methods compatible with cached probabilities.

## Proposed controls, untested

Keep K1 teachers, student and budget fixed. Solve Eq. 15 over valid utterances per batch and detach the weights. A cap of 1/3 must recover K1. Try 2/3 for adaptive weights. Track true mass and rival changes. If useful, match the new true mass while preserving K1 conditional rival probabilities to isolate redistribution.

Separately try K3 for 30%, retain two rivals for 40%, then K1 for 30%. Preserve true mass and distribute residual tail mass uniformly. This adapts DeepKD to soft targets. Reverse the schedule to control for total exposure. Rebuild baselines under validation selection for confirmatory comparisons.
