#!/bin/bash
set -eu
export PYTHONPATH="$PWD/code" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
sha256sum kd.py generations.py generations.sh >manifest.txt
launch() {
    local group=$1 gpu=$2 seed info name
    shift 2
    CUDA_VISIBLE_DEVICES="" "$py" generations.py prepare "$group" >logs/cache_$group 2>&1
    for seed in "$@"; do
        name=${group}_$seed
        info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
        test "${info#*,}" -gt 3200
        echo "$(date -u) $name $gpu $info pid=$BASHPID" >>jobs.txt
        CUDA_VISIBLE_DEVICES="${info%,*}" "$py" generations.py train "$group" "$seed" >logs/train_$name 2>&1
        CUDA_VISIBLE_DEVICES="" "$py" generations.py verify "$group" "$seed" >logs/check_$name 2>&1
    done
}
pids=()
for s in 0 1 42; do
    launch "S$s" 2 "$s" &
    pids+=("$!")
done
for group in T3 P01 P02 P12; do
    launch "$group" 3 0 1 42 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
test "$status" = 0
echo complete
