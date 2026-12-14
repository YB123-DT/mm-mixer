#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/data2/yb/reproduction_envs/s0/bin/python
tasks=()
for group in A1 A4 TV1 TV4 T1; do
    for seed in 0 1 42; do tasks+=("${group}_$seed"); done
done
lane() {
    local i=$1 gpu=$((($1+2)%4)) uuid free job
    while ((i<${#tasks[@]})); do
        job=${tasks[i]}
        read -r uuid free < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ,)
        ((free>3200))
        echo "$(date -u) $job $gpu $uuid $free"
        CUDA_VISIBLE_DEVICES=$uuid "$P" -u -m experiments.o2_m3ed.audio "${job%_*}" "${job#*_}" >"$job.log" 2>&1
        i=$((i+8))
    done
}
pids=()
for i in {0..7}; do lane "$i" & pids+=("$!"); sleep 1; done
for pid in "${pids[@]}"; do wait "$pid"; done
CUDA_VISIBLE_DEVICES='' "$P" -m experiments.o2_m3ed.audio report
