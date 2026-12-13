#!/bin/bash
set -eu
py=/data2/yb/reproduction_envs/s0/bin/python
export PYTHONPATH="$PWD/code" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum kd.py temperature.py temperature.sh >manifest.txt
CUDA_VISIBLE_DEVICES="" "$py" temperature.py
pids=()
for mode in D2 D3 D4 D5; do
    (
        cd "$mode"
        CUDA_VISIBLE_DEVICES="" "$py" ../kd.py check iemocap 0 >../logs/check_$mode 2>&1
    ) &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
pids=()
for seed in 0 1 42; do
    for pair in D2:0 D3:1 D4:2 D5:3; do
        mode=${pair%:*}
        gpu=${pair#*:}
        (
            name=${mode}_$seed
            info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
            test "${info#*,}" -gt 3200
            echo "$(date -u) $name $gpu $info pid=$BASHPID" >>jobs.txt
            cd "$mode"
            CUDA_VISIBLE_DEVICES="${info%,*}" "$py" ../kd.py train iemocap "$seed" >../logs/train_$name 2>&1
            CUDA_VISIBLE_DEVICES="" "$py" ../kd.py verify iemocap "$seed" >../logs/verify_$name 2>&1
        ) &
        pids+=("$!")
        sleep 2
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
test "$status" = 0
echo complete
