#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/code CUDA_VISIBLE_DEVICES=""
for ds in iemocap meld f1 f4; do
 n=9
 if [ "$ds" = iemocap ]; then n=6; fi
 while [ "$(grep -l "^0$" ${ds}_R*.exit 2>/dev/null |wc -l)" -lt "$n" ]; do
   [ ! -f queue_exit ] || exit 1
   sleep 12
 done
 /data2/yb/reproduction_envs/s0/bin/python -m experiments.o2_seedkd.rs_report "$ds"
done
