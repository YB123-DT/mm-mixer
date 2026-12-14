#!/usr/bin/env bash
set -eu
export PYTHONPATH=$PWD/code OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
pids=()
for ds in iemocap f4 meld f1; do
  until [[ $(grep -l '^0$' "${ds}"_B*.exit 2>/dev/null | wc -l) -eq 12 ]]; do
    [[ ! -f exitcode ]] || exit 1
    sleep 15
  done
  /data2/yb/reproduction_envs/s0/bin/python -m experiments.o2_brake.eval "$ds" >"$ds.eval" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
