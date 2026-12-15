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

## CE gate controls

In a fresh sibling folder O2_MSCR_Gates_20261215 use the same setup. Run check.py with M3 and M4 separately. Substitute M3 and M4 for M1 and M2 in the queues and run `python3 report.py gates`. Both use CE only as the main task. M3 fixes the gate at 1. M4 takes the detached range of JS among available modalities per utterance divided by ln 2. Both terms receive the same gate. No new parameters. The recorded runs used GPU 6 for IEMOCAP, 0 for M3 on f4, 1 for M4 on f4 seed 0 and 6 for the remaining jobs. M3 and M4 both retain the trained probes for the synergy reference.

## Projection gradients on M3ED④

Use the same setup.sh in O2_MSCR_Projection_20261215 on biggpu. Run check.py for M3 and M5 through M8 on GPU 6. Run each group in M5 M6 M7 M8 with `bash lane.sh f4 6 "$group"` in separate tmux sessions projM5 through projM8, then `python3 report.py projection`. All runs use hard CE and a unit gate. The connected setting allows both MSCR objectives to backpropagate into projections. Unimodal probes always use detached inputs. See [results](../../results/o2_mscr/projection/).

## Cross-dataset CE controls

Use the setup above in O2_MSCR_Cross_20261215 and append the SHA256 of ../O2_KDHigh_20261213/meld/kd.py to snapshot.sha. Run check.py with each of M7_light, M7, M8 and M4_nodetach. Run lane.sh with dataset, healthy host GPU index and group for each combination of iemocap, meld, f1 and f4 except the already verified f4 M7/M8 runs. Use python3 report.py cross to include those two archived groups. M4_nodetach detaches the gate value but keeps MSCR gradients through the input projections. The same probe isolation and mask checks apply.

Recorded host GPUs on biggpu were 6 for IEMOCAP, 0/1 for MELD, 6 for f1 M7/M8, 0/1 for f1 M7_light/M4_nodetach, 5/7 for f4 M7_light/M4_nodetach. See [results](../../results/o2_mscr/cross/).
