# Teacher count under pure KL

This is a new experiment. The [older sweep](../../results/o2_kd_count) used 0.3 KL and 0.7 CE. Here all student runs use T=1 and 100% KL. Reuse the three-teacher T1_A1 checkpoints. Fixed nested teacher seeds are the first n of 0, 1, 42, 43, 44. Students use 0, 1, 42 independently. The single-teacher control always uses teacher 0. Changing n also changes teacher identity. No student pool was selected by searching seed subsets. Test WF1 peaks are exploratory and do not estimate held-out improvement without selection bias.

## Diagnostics

count.py checks the cached training label order and original teacher/checkpoint hashes, reconstructs the archived three-teacher targets, and averages over all subsets for prediction stability. Each fixed-size training experiment uses only the first subset. The stop arm keeps the first two teachers if they agree on both top prediction and best alternative to the primary annotation. Other turns use all five. All five teachers were available offline. Effective teacher counts concern target construction only, not measured speedups. Historical labels and upstream feature context follow the existing checkpoints.

stability.py compares all ten pairs against their disjoint three-teacher complements on the same training turns. The two judges may share training data and architecture. This is reproducibility across seeds, not correctness. Within primary agreement, match by training label and bins of maximum mean probability of width 0.05, weighting by smaller bin count. The two columns in each comparison are agreement then disagreement about the strongest alternative.

information.py uses non-primary probabilities a_i from one pool and b_i from a disjoint pool. Within annotated class y define R_y by normalizing the sum of a_i. Compare a_i normalized per example against this class reference by summing b_i times the log probability ratio, divided by total b mass. With b=a this is conditional mutual information under the empirical distribution that samples turns in proportion to non-primary mass, then samples a competitor. For independent teacher seeds the statistic is a predictive log-score difference and can be negative. No new human labels are used.

## Controls

collapse.py replaces each non-primary vector by its sum times R_y, optionally grouping by annotated class and primary probability bins of width 0.02. It preserves the full class-by-competitor probability mass table within groups and every primary probability. For any fixed group-level distribution v, the weighted sum of KL divergences to v splits into the sum to R plus total weight times KL(R || v), by expanding the logs and summing by class. This makes R the unique best constant distribution on observed support. The control also maximizes total target entropy under these mass constraints, so it changes entropy. Use the earlier fixed-entropy swap as a complementary check.

## Execution

biggpu /data2/yb/multimodalERC/O2_CountPure1219. Base 6037419. s0 Python. See hashes and launch records. Run count.py DATASET prepare once for each dataset, stability.py and information.py on CPU, collapse.py iemocap for the full distribution controls. The checkpointed student training intervention has no inference-time change.

On biggpu run the following after staging scripts in a new sibling directory and checking free resources and UUIDs. The archived queues used GPU 7 for IEMOCAP, 1 and 0 for MELD. Never run two queues for the same group. On this run the first MELD seed 0 in mode 5 was started serially with meld.sh, then the launcher was retired and batch.sh handled the remaining seeds. extra.sh handled modes 1 and 4. The other launcher skipped those completed jobs. The hash record includes the two archived kd.py implementations. Training configs and environment.txt remain with the runs.

    bash queue.sh iemocap/5 iemocap/2 iemocap/stop iemocap/4 iemocap/1
    bash queue.sh iemocap/confidence iemocap/class
    bash batch.sh meld/5 meld/2 meld/stop
    bash extra.sh meld/1 meld/4
    bash extra.sh meld/confidence meld/class

Run report.py then export.py in the same directory. Copy the private directory to ../mm_counts_private outside the local repository. Run paired.py from the repository root with the private inputs of ../o2_rival_pairing available. Paired contrasts use 3,000 shared draws of complete dialogues with replacement across seeds and models. Each score is recomputed from class confusion matrices. The intervals do not include teacher sampling or checkpoint selection uncertainty. Raw prediction files stay private.

## Results

42 new student runs passed reload verification. Six original T1_A1 runs were reused. See scores.txt (seed order 0, 1, 42), intervals.txt, jobs.txt and hashes.

|Teacher targets|IEMOCAP|MELD|
|---|---:|---:|
|1|72.50 ± 0.51|66.42 ± 0.11|
|2|72.72 ± 0.70|66.69 ± 0.15|
|3|73.35 ± 0.05|66.66 ± 0.11|
|4|73.24 ± 0.24|66.62 ± 0.13|
|5|73.24 ± 0.07|66.51 ± 0.16|
|2 or 5|72.90 ± 0.63|66.71 ± 0.13|
|3, class replacement|72.45 ± 0.52|65.90 ± 0.07|
|3, class and confidence replacement|72.62 ± 0.53|66.05 ± 0.12|

No teacher count change improves both means. All paired count intervals include zero. The two-pool stop rule uses on average 2.74 and 2.58 teacher outputs per turn, respectively. It loses 0.45 on IEMOCAP. No computational reduction was measured. Replacing conditional probabilities hurts all six runs with confidence grouping, but both paired intervals include zero. The class-only MELD contrast excludes zero before adjustment for multiple comparisons. The training-only disjoint seed tests (stability.txt and information.txt) indicate competitor identity is less stable when teachers disagree, but these examples carry little total non-primary probability. No causal attribution to disagreement is warranted.

Operational record: tmux CountPure1219 and Null1219 used GPU 7, CountMeld1219 and CMB1219 used GPU 1, CMExtra1219 and NullMeld1219 used GPU 0. Per-run PID list ends with the verification count. GPU 6 failed an allocation check, no training was launched there. Use collapse.py for both datasets. The exploratory choice of radius and thresholds and the fixed nested pool limit generalization.
