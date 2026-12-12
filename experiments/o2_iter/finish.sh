#!/bin/bash
set -eu
while [ "$(find runs -name verify.json |wc -l)" -lt 36 ]; do
  if grep -Eq '^done .*\) [^0]' jobs.txt; then exit 1; fi
  sleep 20
done
export CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while true; do
  read -r uuid free util < <(nvidia-smi -i 0 --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  test "$uuid" = "$CUDA_VISIBLE_DEVICES"
  if ((free>4000 && util<40)); then break; fi
  sleep 20
done
/data2/yb/reproduction_envs/s0/bin/python trace_iter.py baseline s1 s2 s3 s4 r2 r3 r4
echo verified
