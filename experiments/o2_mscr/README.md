# O2 MSCR adaptation

Adapt [MSCR equations 7–11 and Table 6](https://arxiv.org/pdf/2610.24395) to three causal O2 streams. Activate from step one throughout. Use the Transformer settings in PARAMS and the original log-sum-exp smooth maximum. It emphasizes large JS values and has no extra cutoff. For each modality, cycle a random ordering of valid available batch positions at the first block input. Exclude missing modalities from aggregation and require two available modalities. The O2 blocks run deterministically on detached projected features for the regularizer only. The main path retains dropout. JS can include changes propagated from earlier utterances.

Three independent training-only linear probes on detached features use AdamW at 0.001 and CE. Their pre-update predictions set the best-unimodal gate and mean-probability reference. M1 uses CE, M2 uses the original three-teacher T=1 pure KL as its main loss. Both regularizers use training labels, so M2 includes hard-label information. No trainable probe is added at inference. This is a transfer of the regularizer, without the paper's full MCR training pipeline.

On biggpu use a fresh sibling directory of O2_Phase_20261215 under /data2/yb/multimodalERC. Recorded run O2_MSCR_20261215 uses that frozen snapshot plus the files here. The setup script adapts only the isolated M3ED runner. Use the s0 environment and available healthy devices. The recorded queues used 6 for IEMOCAP, 0 for M1 and 1 for M2 on M3ED. Logs and job metadata remain on biggpu.

```bash
bash setup.sh
. ./env.sh
export PYTHONPATH=.
CUDA_VISIBLE_DEVICES=GPU-e4cafb17-818e-216a-b94a-7440063a9153 "$py" check.py
for g in M1 M2; do
    c=0
    if [[ $g = M2 ]]; then c=1; fi
    tmux new -d -s mscr$g "bash lane.sh iemocap 6 $g >ie$g.queue 2>&1 && touch ie$g.done"
    tmux new -d -s mscrf$g "bash lane.sh f4 $c $g >f4$g.queue 2>&1 && bash lane.sh f1 $c $g >f1$g.queue 2>&1 && touch f$g.done"
done
# After all four markers
python3 report.py
```
