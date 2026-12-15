# Five-stage O2 probability distillation

Use biggpu under /data2/yb/multimodalERC/O2_Phase_20261215. The snapshot reuses zkd.py, env.sh and experiments/ from ../O2_ZKD_20261215, corresponding to commit 1c76c83. Stage logits and train labels come from ../O2_KDStage_20261214 and ../O2_KDStageCross_20261214. The separate P0 baseline uses the previously selected teachers in O2_KDHigh and O2_M3ED_F{1,4}Peak. No teacher training is required.

Run from the isolated directory containing phase.py, lane.sh, report.py and the snapshot.

```bash
. ./env.sh
export PYTHONPATH=.
sha256sum phase.py lane.sh env.sh zkd.py experiments/*/*.py ../O2_KDHigh_20261213/iemocap/kd.py >snapshot.sha
"$py" phase.py prepare
for g in P1 P2 P3; do
    tmux new -d -s o2ph$g "bash lane.sh iemocap 6 $g >ie$g.queue 2>&1 && bash lane.sh f4 6 $g >f4$g.queue 2>&1 && bash lane.sh f1 6 $g >f1$g.queue 2>&1 && touch $g.done"
done
# Run after all three .done markers appear.
python3 report.py
```

Each stage averages the three TAV teachers' softmax probabilities on training dialogues at T=1. Pure forward KL uses valid utterances only. P1 averages the five targets uniformly throughout. P2 uses the stages in chronological order, P3 in reverse. Each occupies 20% of the student budget. IEMOCAP uses 100 epochs at LR 0.0005 and M3ED uses 50 at 0.0000625, both with AdamW, cosine decay, 32 dialogues and seeds 0, 1, 42. Stage indices in job.json are zero-based, with -1 for uniform averaging.

P2 versus P3 isolates order under the same cosine schedule. Learning rates and cumulative exposures at individual peaks can differ. P0 differs in checkpoint selection and teacher runs. Report test peaks as exploratory only. Verify reloads and record M3ED validation-selected test scores separately.
