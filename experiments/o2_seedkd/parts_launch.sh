#!/bin/bash
set -eu
export PYTHONPATH="$PWD/code" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
test "$(grep -c 'KL and gradients verified' prepare.log)" -eq 2
sha256sum kd.py parts.py parts_launch.sh >manifest.txt
run_lane() {
    local gpu=$1 ds=$2 seed=$3 info uuid name mode
    shift 3
    for mode in "$@"; do
            name=${mode}_${ds}_${seed}
            info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
            uuid=${info%,*}
            test "${info#*,}" -gt 3400
            echo "$(date -u) $name $gpu $info pid=$BASHPID" >>jobs.txt
            CUDA_VISIBLE_DEVICES="$uuid" "$py" parts.py train "$mode" "$ds" "$seed" >logs/$name 2>&1
            CUDA_VISIBLE_DEVICES="" "$py" parts.py verify "$mode" "$ds" "$seed" >logs/check_$name 2>&1
    done
}
pids=()
for seed in 0 1 42; do
    case $seed in
        0) a=0; b=1;;
        1) a=2; b=3;;
        42) a=3; b=2;;
    esac
    for gpu in "$a" "$b"; do
        if [ "$gpu" = "$a" ]; then set -- K6T K4 K3; else set -- K6N K5; fi
        for ds in meld iemocap; do
            run_lane "$gpu" "$ds" "$seed" "$@" &
            pids+=("$!")
            sleep 2
        done
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo complete
