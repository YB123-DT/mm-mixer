#!/usr/bin/env bash
set -eu
export PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
sha256sum kd.py launch.sh >manifest.txt
pids=()
for seed in 0 1 42; do
    for ds in iemocap meld; do
        gpu=2
        if [ "$ds" = meld ]; then gpu=3; fi
        (
            name=kd_${ds}_$seed
            info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
            uuid=${info%,*}
            test "${info#*,}" -gt 4300
            echo "$(date -u) $name $gpu $info pid=$BASHPID" >>jobs.txt
            CUDA_VISIBLE_DEVICES="$uuid" "$py" kd.py train "$ds" "$seed" >logs/$name 2>&1
            CUDA_VISIBLE_DEVICES="" "$py" kd.py verify "$ds" "$seed" >logs/check_$name 2>&1
        ) &
        pids+=("$!")
        sleep 3
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo complete
