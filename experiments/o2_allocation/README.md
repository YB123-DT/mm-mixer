# What does a student allocate to individual turns?

Exploratory follow-up to [v059](../../paper/Main.tex). Training code and all individual predictions stay separate from the released paper. The main checkpoints remain unchanged.

## 1. What exchange removes

For a fixed symmetric graph of eligible cross-dialogue pairs, let e_i be the one-hot reference competitor and J_i the judge score vector. Use symmetric nonnegative edge weights w_ij and Z = sum_ij w_ij > 0 over ordered edges. The observed score is exactly

    A = sum_ij w_ij J_i · (e_i − e_j) / Z
      = sum_ij w_ij (J_i − J_j) · (e_i − e_j) / (2Z).

Swap indices in half the first sum to obtain the second. A judge constant on every matched edge contributes zero. Under exact matching and independent draws from the same conditional distribution the expected score within a stratum is the sum of conditional covariances of the score and reference indicators. The actual graph also uses approximate probability matching, repeated endpoints and dialogue exclusions. Its average is a graph statistic. It need not equal the average over the population of turns. See [Fisher et al., section 8.2, eq. 8.3](https://jmlr.org/papers/volume20/18-760/18-760.pdf) for the distinct inverse-probability weighting argument. We use w_ij=1/sqrt(deg_i deg_j) as a sensitivity check, not an unbiasedness correction.

If a current-only judge is L-Lipschitz from TV of the matching probabilities to maximum absolute score difference, then |A| <= L times the matching radius. This follows because the L1 norm of e_i−e_j is at most two. Hard argmax need not satisfy the condition.

Counterexample. Two different turns have identical current-only teacher predictions, the same label and different reference competitors. A judge reads an unobserved word in each current turn that identifies its competitor. It scores one without any history. Conversely, a judge that uses history but always selects the same competitor within a stratum scores zero. Thus neither positive A nor zero A identifies history use. Holding the graph fixed, define D = A(KD)−A(CE). A positive D(full)−D(single) measures a change in relative alignment. It can also arise from shared errors, lack of robustness to history removal or differences in upstream features.

## 2. Exact KL decomposition

Let q_i and p_i be teacher and student distributions over classes and y_i the label. Write m_i=1−q_i(y_i). Let u_i and v_i be the conditional teacher and student distributions excluding y_i. Define two nonnegative arrays a_ic=m_i u_ic and b_ic=m_i v_ic. Both use the teacher's m_i. For any partition g_i including y_i, set A_gc and B_gc to the respective column sums within g. Ignore columns of zero teacher mass. For N valid turns, the mean forward KL decomposes into three nonnegative terms:

    Binary = mean_i KL_Bern(q_i(y_i) || p_i(y_i))
    Marginal = sum_gc A_gc log(A_gc/B_gc) / N
    Allocation = sum_gc A_gc KL(a_.c/A_gc || b_.c/B_gc) / N, restricted to g.

Proof. Apply the [target/non-target KL chain rule](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.pdf) first. The remainder is sum_ic a_ic log(a_ic/b_ic)/N. Factor each ratio into A_gc/B_gc times the ratio of the normalized columns. The grouped arrays have equal total mass per group, so Marginal is a sum of scaled KL terms. This is a chain rule application, not a new general KL identity.

For a student non-target logit z_ic, set d_ic = b_ic A_gc/B_gc − a_ic. The Allocation gradient is (d_ic − v_ic sum_k d_ik)/N. It is zero for the target logit. The extra term couples rows via A and B. With weight one the objective and gradient recover ordinary KL. With weight zero, exchanging two different conditional student rows of equal teacher mass within a class leaves Binary and Marginal unchanged if target probabilities stay fixed. Allocation can change. For example q1=(.6,.3,.1), q2=(.6,.1,.3) with first class annotated and p1=q2, p2=q1 gives Binary=Marginal=0 and Allocation=.2 log(3). A singleton group has zero Allocation. Positive weights share the unconstrained optimum p=q. Changing the weight changes optimization, not teacher information.

This decomposition is computed within a minibatch during training, over noninitial turns of a whole split for diagnostics. Grouping by label alone makes Allocation sensitive to any within-class differences, including current-turn evidence. It is not a history-only term. Setting its weight to zero retains coupled aggregate constraints and the binary signal. Neither treatment removes all turn-specific knowledge.

## 3. Archived diagnostic

Run allocation.py then audit.py from the repository root with the inputs described in [paired exchange](../o2_rival_pairing/README.md). For each rotation two reference teachers supply full-history q. Keep q, pairs and annotated labels fixed while removing downstream history only from the remaining judge and its student. In the KL diagnostic use all noninitial turns, including unmatched ones. Average over three rotations, conditional on selected checkpoints.

|Dataset|Symmetric D full (pp)|D single (pp)|Interaction (pp)|Allocation CE minus KD full (nats)|Single (nats)|
|---|---:|---:|---:|---:|---:|
|IEMOCAP|3.272|0.098|3.173|0.01710|−0.00929|
|MELD|2.749|−0.215|2.964|−0.00239|−0.03035|
|M3ED f4|2.156|−0.067|2.223|0.01542|0.00180|

MELD is a counterexample to equating stronger leading-competitor alignment with lower full allocation KL. A positive interaction alone does not imply lower contextual KL. No claim of transfer to primary WF1 follows from these diagnostics.

## 4. Controlled training

On biggpu in /data2/yb/multimodalERC/O2_Allocation1219 with base 3eedee1 and the scripts hashed in hashes, run bash launch.sh 0 iemocap 0 and bash launch.sh 1 iemocap 1.5, followed by the identical commands replacing iemocap with meld. Check device UUIDs first. Sessions alloc0, alloc1, MAlloc0, MAlloc1, per-seed logs and environment.txt are stored with the jobs. Reuse the T1_A1 archived three-teacher probability averages at temperature one. No human secondary labels, input edits or new parameters. The only objective change is (scale − 1) times Allocation. Checkpoints use the same exploratory test WF1 peak rule as the earlier English models. Report all seeds and compare paired differences without attributing selection-independent uncertainty.

Run report.py on the server after reload verification. Run replay.py DATASET with the s0 interpreter on CPU, then export.py. Keep the two generated npz archives and exported JSON predictions in ../mm_alloc_private outside the repo. From the local repo root run measure.py DATASET and paired.py. These recompute the original paired exchange statistic and full-dialogue bootstrap (3,000 draws). Unlike audit.py, measure.py pools all ordered edges with unit weights across rotations exactly as in v059. First predictions under history removal must match, and archived full predictions and all labels must agree. The paired bootstrap conditions on the fitted models.

Related work also studies [intra- and inter-sample contrastive logit alignment](https://arxiv.org/abs/2404.14109). This experiment uses a within-annotated-class column conditional KL instead of instance discrimination. No claim of priority is implied.

## 5. Result

All 12 new checkpoint reloads passed. See scores.txt for seeds 0, 1, 42 and intervals.txt for original minus intervention, conditioning on test-selected checkpoints. See iemocap.txt and meld.txt for fixed reference pairs. Changes are descriptive.

|Allocation coefficient|IEMOCAP WF1|MELD WF1|IEMOCAP D(full) pp|MELD D(full) pp|
|---|---:|---:|---:|---:|
|0|73.15 ± 0.41|66.63 ± 0.10|1.73|2.61|
|1 (original)|73.35 ± 0.05|66.66 ± 0.11|2.23|3.60|
|1.5|73.16 ± 0.30|66.71 ± 0.15|2.13|3.29|

Removing the term leaves positive contextual agreement gains. Increasing it reduces D(full) on both corpora even though MELD interaction rises because D(single) is more negative. None of the four paired WF1 intervals excludes zero. Retain the original model. No M3ED student training was performed in this pilot.
