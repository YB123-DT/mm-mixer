#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD/code"
P=/data2/yb/reproduction_envs/s0/bin/python
CUDA_VISIBLE_DEVICES='' "$P" -m experiments.o2_seedkd.final_rank prepare
bash experiments/o2_seedkd/folds.sh finalRank flat90 permRank
CUDA_VISIBLE_DEVICES='' "$P" -m experiments.o2_seedkd.final_rank report
