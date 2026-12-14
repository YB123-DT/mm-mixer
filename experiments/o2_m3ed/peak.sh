#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/data2/yb/reproduction_envs/s0/bin/python
run() {
    local g=$1 uuid free util
    shift
    [[ "$g" =~ ^[0123]$ ]]
    read -r uuid free util < <(nvidia-smi -i "$g" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
    ((free>3200))
    echo "$(date -u) $uuid $free $util $*"
    CUDA_VISIBLE_DEVICES=$uuid "$P" -u -m experiments.o2_m3ed.peak "$@" >"$1.log" 2>&1
}
pids=()
jobs=()
weights=(0 0.1 0.3 0.5 0.7 1)
if [[ ${ENDPOINTS_ONLY:-0} == 1 ]]; then weights=(0 1); fi
for s in 0 1 42; do
    for w in "${weights[@]}"; do jobs+=("${w}_$s"); done
done
for ((i=0;i<8 && i<${#jobs[@]};i++)); do
    group=()
    for ((j=i;j<${#jobs[@]};j+=8)); do group+=("${jobs[j]}"); done
    run "$(((i+2)%4))" "${group[@]}" &
    pids+=("$!")
    sleep 1
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed==0)) || exit 1
run 2 report
