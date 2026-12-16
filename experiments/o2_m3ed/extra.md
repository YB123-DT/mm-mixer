# M3ED f4 comparison adapters

Runs use the unmodified causal DialogueRNN and Ada2I model sources in
`/data2/yb/paper/tsne_baselines_20260728` on biggpu. Each run has the same f4
feature checksum, official split and label order as the MM-Mixer, CSS, SDT and
CDCP runs. The model sources are frozen in `native/{dialoguernn,ada2i}` inside
`/data2/yb/multimodalERC/M3ED_extra_1216`. The hashes are recorded in
`results/o2_m3ed/extra/manifest.sha256`. The data and model weights stay on
the server.

- DialogueRNN uses the MELD causal architecture, concatenates T/A/V at input,
  and runs both recurrent streams forwards. Classifier attention has a prefix
  mask. Per-row speaker selection uses batched indexing. Train for 100 epochs
  with Adam at 0.0005, weight decay 0.00001, batch 30 and dropout 0.1.
- Ada2I uses its MELD configuration with the M3ED widths, two speakers and seven
  labels. Attention uses a triangular mask and prefix means. Train for up to
  50 epochs with Adam at 0.00013, weight decay 1e-8, batch 10, hidden width 200,
  dropout 0.5, gradient modulation from epoch 4, and early stopping after
  20 epochs without improved validation WF1. The evaluation path skips the
  label-dependent training modulation calculations.
- Both select by validation WF1, reload the selected checkpoint and verify
  the same validation score before evaluating test. Standard deviations
  are sample standard deviations.

From the frozen workspace with `extra.py`, `extra_fast.py`, `extra_collect.py` and the
repository's `experiments/o2_m3ed/run.py`, `features.json` and
`experiments/o2_architecture/model.py`, bind a healthy GPU by UUID. The
original six jobs used biggpu GPU 5, UUID
`GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62`. Use a fresh run directory.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
for model in dialoguernn ada2i; do
    for seed in 0 1 42; do
        /data2/yb/reproduction_envs/s0/bin/python -u extra.py "$model" runs "$seed" >"$model.$seed.log"
    done
done
/data2/yb/reproduction_envs/s0/bin/python extra_fast.py benchmark
for seed in 0 1 42; do
    /data2/yb/reproduction_envs/s0/bin/python -u extra_fast.py "$seed" >"ada2i.$seed.fast.log"
done
/data2/yb/reproduction_envs/s0/bin/python extra_collect.py
```

Both initial seed-0 launch attempts stopped before optimization because the
early remote snapshot of the batching helper did not accept a batch size.
Their logs are preserved in `failed_api/`. All six active runs use the
current shared loader with a batch-size argument.

Run `extra_verify.py dialoguernn` and `extra_verify.py ada2i` from the remote
workspace with the trained seed-0 checkpoints to check prefix consistency.
During training we used the then-current best validation checkpoints. On one
validation dialogue, perturbing the future inputs and speakers changed prior
log-probabilities by exactly 0 for both models. Shortening the dialogue and
batching with a longer dialogue changed these values by less than 0.00001.
This is a smoke test of the downstream models. It says nothing about the
features' upstream training protocol.

The local watcher `extra_watch.sh` queries the live tmux runs on biggpu every
three minutes. After all six finish, it validates the code hashes and selection
history and fetches aggregate metrics, per-run histories and seed-0 configs.

## Ada2I acceleration

The initial jobs on GPU 5 showed substantial host synchronization overhead
when modulation was enabled. The equivalent run uses
`extra_fast.py` on GPUs 2 and 7 after the prior graph jobs leave those GPUs.
The original jobs are kept separate in `runs/`. The decision to use
`fast/` for Ada2I is based only on numerical equivalence and timing before
observing any test predictions. The modified implementation uses one indexed
gather of target probabilities per modality and one transfer of the stacked
gradient standard deviations per batch. The summation order, parameter order,
noise generation and optimizer are preserved.

Run `python extra_fast.py benchmark` before `python extra_fast.py SEED`.
The benchmark checks exact equality of predictions, loss, score ratios, RNG
state, gradients and optimizer-updated weights over eight training batches with
modulation enabled. See `fast_audit.json`. The final collector also verifies
the reference and accelerated validation WF1 history over their common
prefix, before accepting the accelerated results. The queue script contains
the process IDs for this launch only.

All three original Ada2I runs also finished. Bytewise comparisons of each
full metrics JSON (including validation histories, best epoch and test
metrics) matched its accelerated counterpart exactly. The released three
seeds are counted once.
