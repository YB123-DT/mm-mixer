#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/code"
P=/data2/yb/reproduction_envs/s0/bin/python
gpus=(0 1 3 0 1 3)
jobs=()
for m in "$@"; do for s in 0 1 42; do jobs+=("$m $s"); done; done
lane(){
    local i=$1 gpu=${gpus[$1]} uuid free util job
    while (( i<${#jobs[@]} )); do
        job=${jobs[i]}
        while true; do
            read -r uuid free util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
            ((free>3500)) && break
            sleep 15
        done
        echo "$(date -u) $job $gpu $uuid $free $util"
        CUDA_VISIBLE_DEVICES=$uuid "$P" -u -m experiments.o2_seedkd.cross_stage $job >"${job// /_}.log" 2>&1
        i=$((i+6))
    done
}
pids=()
for ((i=0;i<6 && i<${#jobs[@]};i++)); do lane "$i" & pids+=("$!"); sleep 1; done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
