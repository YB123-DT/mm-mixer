# Rival-emotion supervision for a single causal O2 student

[Evidence and limitations](../../results/o2_rival_support/README.md) · [Comparisons](protocol.md) · [Target construction](decompose.py) · [Three-teacher allocations](budget.py)

For the 73.82 experiment, run `decompose(bundle, "identity")` in this directory. A bundle has training-only teacher probabilities `p[N, 3, C]` in seed order 0/1/42, primary label indices `y[N]`, fractions of raters selecting each task class `h[N, C]` and a boolean annotation mask `valid[N]`. The API returns the student's fixed target and aggregate diagnostics. No raw annotator IDs are required. For a single batch of normalized votes and teacher means, `panel.transfer(q, y, votes)` computes the same projection. Provide zero vote rows for missing annotations.

```python
import torch
from decompose import decompose

b = dict(p=torch.tensor([[[.70, .20, .10]]]).expand(-1, 3, -1),
         y=torch.tensor([0]), h=torch.tensor([[2/3, 1/3, 0.]]),
         valid=torch.tensor([True]))
target, stats = decompose(b, 'identity')
torch.testing.assert_close(target, torch.tensor([[.70, .25263158, .04736842]]))
```

`python -m unittest discover -v` checks normalization, missing votes, gradient-independent target construction, held-out dialogue exclusion and rotation of the three teacher seeds. The training scripts separately check the loss and padding. The teacher-name fields inherited from the baseline in the archival configuration describe the source cache. For three-teacher comparisons use the explicit `ce_seeds`, `vote_seeds`, and `vote_models` of the target recipe to identify participating teachers. A vote-only student never takes the CE logits as supervision in the fixed-budget experiments.

## Reproduction on the original machine

The runners assume the experiment archives on **biggpu** in `/data2/yb/multimodalERC` and access to licensed data. We used Python 3.10.20, torch 2.2.2+cu121, NumPy 1.24.3, SciPy 1.10.1 and scikit-learn 1.3.2. Keep the per-utterance caches private. Use a fresh work area with the same relative layout. The local machine contains the licensed IEMOCAP release. Historical model and data hashes are checked in the runners. A source checkout by itself lacks the pickles, models and raw annotation files.

| Archive | Role |
|---|---|
| MM_Mixer_O2General_20261212 and MM_Mixer_O2Similarity_20261212 | Four held-out training sessions, frozen CE models and their held-out logits |
| O2_KDHigh_20261213/iemocap and O2_E_20261214/iemocap | CSS training order, three CE teachers and original distillation baseline |
| O2_M3ED_20261213/f4, O2_M3E_20261214 and O2_M3ED_F4Peak_20261214 | M3ED wav2vec teachers, model scripts, training probabilities and baseline student scores |
| O2_Support_20261215 | Training-only annotations, targets and IEMOCAP development runs |
| O2_SupportFull_20261215, O2_Panel_20261215 | Full students for the original controls and vote-trained models |
| O2_SupportPaired_20261215 | Read-only links to completed students for paired comparison |
| O2_DirectVote_20261215, O2_Budget_20261215 | Vote-only IEMOCAP teachers without CE fallback, then fixed-budget students |

On the licensed host, run `python human.py /data2/yb/paper/IEMOCAP_extract/IEMOCAP_full_release iem_train.json`. Transfer only this private training tally to O2_Support_20261215. Place this directory's scripts and ../o2_e/agreement.py there. The commands below are for the archival directory layout. Use a healthy, currently free GPU UUID in HEALTHY_UUID, and a fresh directory for each full comparison. Never use host GPU 4 on biggpu. The two launchers check host indices, free memory and load for each training process and restrict visibility by UUID.

```bash
cd O2_Support_20261215
ln -s ../O2_M3E_20261214/experiments .
. ./env.sh
"$py" audit.py
for f in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES="$HEALTHY_UUID" "$py" folds.py cache "$f"
done
"$py" heldout.py
"$py" cv.py initial 0,1,42
"$py" decompose.py split 0,1,42
"$py" reciprocal.py graph 0,1,42
"$py" report_cv.py initial split graph
```

Each full training directory uses copies of this directory's source files along with `o2_e/{conditional,launch,agreement,m3,study,conditional_report,competition_report,retention,shuffle_report,correction}.py`, `o2_seedkd/kd.py` and `o2_candidate/paired.py`, all at its top level. The same Python environment and archived backbone are used throughout. Each step below starts after its dependencies have completed.

```bash
cd ../O2_SupportFull_20261215
bash full.sh identity votes amount human permute crowd centroid cehalf return directed flat
cd ../O2_Support_20261215
CUDA_VISIBLE_DEVICES="$HEALTHY_UUID" "$py" panel_cache.py
SUPPORT_GPUS=0,1,2 "$py" panel.py panel 0,1,42
"$py" report_cv.py initial split graph panel
cd ../O2_Panel_20261215
SUPPORT_GPUS=3,5,6 bash full.sh unaligned classonly equal randomize panel panelfull panelmix panelid panelcross
cd ../O2_SupportPaired_20261215
bash paired.sh cpu
bash paired.sh 6
```

For the fixed-budget experiment, first train the three direct vote-only teachers per IEMOCAP split. For M3ED④ we verify that all training targets already match the earlier direct vote targets. Each triple uses all three seeds and exactly half of its probability mass from each supervision type.

```bash
cd ../O2_DirectVote_20261215
SUPPORT_GPUS=0,1 bash direct.sh
cd ../O2_Support_20261215
SUPPORT_GPUS=2,3,5,6 "$py" budget.py directfit 0,1,42 direct
CUDA_VISIBLE_DEVICES="$HEALTHY_UUID" "$py" direct_cache.py
modes=(onece0 onevote0 onece1 onevote1 onece42 onevote42 halfvote allvotes six)
SUPPORT_GPUS=2,3,5,6 "$py" budget.py trio 0,1,42 "${modes[@]}"
"$py" report_cv.py initial split graph panel directfit trio
cd ../O2_Budget_20261215
SUPPORT_GPUS=0,1 bash full.sh "${modes[@]}"
```

## Run records

Training used T=1 and a pure soft-target loss, with 32 dialogues per batch, weight decay 0.0001 and seeds 0, 1, 42. IEMOCAP uses 100 epochs and LR 0.0005. M3ED④ uses 50 epochs and LR 0.0000625. See `config.json`, `history.json` or `metrics.json`, target hashes, `verified.json` or `verified`, and the adjacent environment snapshots on the host. Full jobs record their PID and GPU UUID in `queue.log`. Development jobs use `<batch>.log` plus a log per run. A failed shell invocation in cv.log exited 127 before any training. The corrected invocation in cv2.log succeeded.

| Revisions | Work and session identifiers |
|---|---|
| ef27d52, a049648, 54ce5e8 | Training audits, split controls and reciprocal references, sessions supportcf, rivalsplit, rivalcf2 and rivalgraph |
| 75363d4, 5663a5a | Full comparisons and teachers trained on vote counts, sessions rivalfull, panelcv and panelfull |
| 479eae3 | Joint resampling and frozen-model replay, sessions rivalpairs and rivalreplay |
| 04bb926 | Direct teachers, rotation and controls, sessions directcv, directvote, triocv and triofull |

The full IEMOCAP experiments preserve historical test-peak selection for comparison. The internal folds hold out one of sessions 1–4, with validation also used for checkpoint selection. M3ED reports both test peaks and validation-selected test scores. Comparing many recipes using the same splits is exploratory. No evaluation uses test votes to predict a class.

To reproduce the extra comparisons, run `CUDA_VISIBLE_DEVICES="$HEALTHY_UUID" "$py" disagreement.py` from O2_Support_20261215 after direct_cache.py. In O2_Budget_20261215 use `PYTHONPATH=iemocap_onece0_0/code:../O2_M3E_20261214 CUDA_VISIBLE_DEVICES="$HEALTHY_UUID" "$py" correction.py replay mean "${modes[@]}"` with the mode list above. The archived session was trioreplay on GPU 6. The teacher-group development audit uses revision a5be928. Accuracy among disagreements includes cases where both groups get the answer wrong. No development statistic is fed back into the student training targets.

## Co-selection and absence of a rival

Use the original three CE teachers. Run `python coannotation.py /data2/yb/paper/IEMOCAP_extract/IEMOCAP_full_release iem_pairs.json` on the licensed host. Transfer the private training counts to O2_Support_20261215 alongside iem_train.json. A co-selection counts one mark for another emotion when the same rater also marked the main class. The scripts check that co-selections and other marks sum to the original counts for every valid turn. No test annotations are used as student targets. The diagnostic in rival_quality.py reads validation annotations only for evaluation.

These commands show the archival directory names. Copy the full source set described above to each new full and paired directory before running. Run the paired commands only after all required student checkpoints have been verified. The first compares saved predictions or reloaded checkpoints using 3,000 common dialogue bootstrap replicates. The second recomputes student outputs and counts retained and corrected decisions relative to the original teacher ensemble.

```bash
cd O2_Support_20261215
. ./env.sh
"$py" coannotation.py
SUPPORT_GPUS=0,1,2,3 "$py" joint.py counts 0,1,42
cd ../O2_Coannotation_20261215
SUPPORT_GPUS=5,6,7 bash full.sh joint reverse reassign unanimous
cd ../O2_CoannotationPaired_20261215
bash paired.sh cpu counts
bash paired.sh 6 counts

cd ../O2_Support_20261215
CUDA_VISIBLE_DEVICES="$HEALTHY_UUID" "$py" rival_quality.py
SUPPORT_GPUS=0,1,2,3 "$py" clear.py clear 0,1,42
"$py" report_cv.py initial split graph panel directfit trio counts clear
cd ../O2_Clear_20261215
SUPPORT_GPUS=5,6,7 bash full.sh clearonly clearmean clearrandom skill skillshare skillshuffle
cd ../O2_ClearPaired_20261215
bash paired.sh cpu clear
bash paired.sh 6 clear
```

| Revision | Source or session |
|---|---|
| 3e18478, cc4cc4a, 43917dd | Co-selection counts, countscv, countsfull, countspairs, countsreplay |
| 7f43d8e | Rival distribution diagnostic on host GPU 5 |
| ef2e447 | clearcv, clearfull, clearpairs, clearreplay |

After training, run `"$py" check_targets.py` with the environment from env.sh inside O2_Support_20261215. This checks all 24 training target files and their links to the 72 student runs for the co-selection and no-rival comparisons, including identity and human. In the M3ED configs, `target_sha256` hashes the original three-teacher tensor. The actual student target file digest is `conditional.cache`. For IEMOCAP it is `training.kd_meta.cache`. The student loss is checked against the fixed target in the training scripts.

On 2026-12-15 UTC the six new recipes used host GPUs 0–3 for 72 internal validation jobs and GPUs 5–7 for 36 full jobs. The first fold started at 03:00:06 and the last completed at 03:11:27. The first full run started at 03:00:26 and verification of the final full run completed at 03:10:27. The last replay completed at 03:12:54. Median elapsed seconds per training job were 74.5 for an internal fold, 98 for IEMOCAP and 97 for M3ED④. These concurrent wall times include launch and evaluation overhead. They do not measure inference latency.

For the exported summaries, run `python experiments/o2_rival_support/check_results.py` from the checkout with Python 3.10 or later. This requires only the standard library. It checks complete seed and fold coverage, training target digest agreement across seeds, replay scores, paired differences, and fold summaries. Verifying the original target files, labels and predictions requires the private archives and the reproduction steps above.
