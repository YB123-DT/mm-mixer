# Per-utterance logit standardization

Adapt the [authors' KD normalization](https://github.com/sunshangquan/logit-standardization-KD/blob/master/mdistiller/distillers/KD.py) to the current three-teacher O2 setup. See [results](../../results/o2_zkd/). T=1 and pure forward KL throughout. The student uses unmodified logits for evaluation.

For each utterance, subtract the mean across classes, then divide by the sample standard deviation plus 1e-7. On the teacher side apply this to each teacher separately, then softmax and average. Stored probabilities are strictly positive. Their logarithms differ from logits by a class-independent shift, removed by centering. No clipping or log of the averaged teacher distribution. On the student side, differentiate through both mean and standard deviation, only on valid utterances.

|Group|Teacher|Student|
|---|---|---|
|Z0|raw|raw|
|Z1|standardized|raw|
|Z2|raw|standardized|
|Z3|standardized|standardized|

## Replay

Run on biggpu in a fresh sibling of the archives in /data2/yb/multimodalERC. The original directory was O2_ZKD_20261215. Copy the three scripts here, plus env.sh and experiments from O2_ThreeViews_20261215. This uses the original CSS training code in O2_KDHigh_20261213/iemocap and the archived M3ED trainer. No teacher or dataset files are published.

    . ./env.sh
    "$py" zkd.py prepare
    sha256sum zkd.py lane.sh env.sh experiments/*/*.py ../O2_KDHigh_20261213/iemocap/kd.py > snapshot.sha

Run bash lane.sh DATA CARD GROUP in separate tmux sessions zkd_DATA_GROUP, redirecting output to DATA_GROUP.queue. GPU 6 runs iemocap Z2/Z3 and f4 Z1/Z2. GPU 7 runs iemocap Z1 and f4 Z3. Each lane runs seeds 0, 1 and 42. UUID-based GPU selection excludes biggpu GPU 4. The sessions record launch times, PIDs and GPU UUIDs. Each run stores job.json, metrics and verification output, alongside a separate log. Run python3 report.py to export scores.csv only after 24 verified entries including six archived controls.

Z0 uses O2_KDHigh_20261213/iemocap/T1_A1 and O2_M3ED_F4Peak_20261214/peak1.0_SEED. Preparation checks teacher checkpoint hashes, the original mean or cache hash, labels or dialogue keys, normalized targets and gradient equivalence including padding. IEMOCAP students use the original fifth-session test peak protocol. M3ED④ teachers use validation selection. Student test peaks are exploratory and validation-selected results are recorded separately.
