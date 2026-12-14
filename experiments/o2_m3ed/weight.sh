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
    CUDA_VISIBLE_DEVICES=$uuid "$P" -u -m experiments.o2_m3ed.weight "$@" >"$1.log" 2>&1
}
pids=()
for seed in 0 1; do
    for i in 0 1 2 3; do
        w=$((2*i+1))
        extra=()
        if [[ $seed == 0 ]]; then extra=("0.${w}_42"); fi
        run "$i" "0.${w}_$seed" "${extra[@]}" &
        pids+=("$!")
        sleep 1
    done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed==0)) || exit 1
run 2 report
