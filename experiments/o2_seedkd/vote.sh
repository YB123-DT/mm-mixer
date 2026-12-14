#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tasks=()
for d in iemocap meld f1 f4; do
  for s in 0 1 42; do
    for mode in vote mass; do tasks+=("$d $mode $s"); done
  done
done
lane() {
  local i=$1 gpu=$2 uuid free util job
  while ((i<24)); do
    job=${tasks[i]}
    while true; do
      read -r uuid free util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
      ((free>3500)) && break
      sleep 15
    done
    echo "$(date -u) $job $gpu $uuid $free $util"
    CUDA_VISIBLE_DEVICES=$uuid /data2/yb/reproduction_envs/s0/bin/python -u -m experiments.o2_seedkd.vote $job >"${job// /_}.log" 2>&1
    i=$((i+6))
  done
}
gpus=(0 1 3 0 1 3)
pids=()
for i in {0..5}; do lane "$i" "${gpus[i]}" & pids+=("$!"); sleep 1; done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
exit "$failed"
