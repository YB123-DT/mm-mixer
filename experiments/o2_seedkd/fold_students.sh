#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD/code"
P=/data2/yb/reproduction_envs/s0/bin/python
while tmux has-session -t '=kdft' 2>/dev/null; do sleep 5; done
test "$(cat teacher_exit)" = 0
CUDA_VISIBLE_DEVICES='' "$P" -m experiments.o2_seedkd.fold_report prepare
bash experiments/o2_seedkd/folds.sh seen oof
CUDA_VISIBLE_DEVICES='' "$P" -m experiments.o2_seedkd.fold_report report
