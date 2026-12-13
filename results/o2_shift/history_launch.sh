#!/usr/bin/env bash
set -eu
export PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
sha256sum history_run.py history_launch.sh > manifest.txt
for ds in iemocap meld; do
    CUDA_VISIBLE_DEVICES="" "$py" history_run.py mask "$ds" 0 1 42 >logs/mask_$ds 2>&1 &
done
for seed in 0 1 42; do
    for ds in iemocap meld; do
        gpu=2
        if [ "$ds" = meld ]; then gpu=3; fi
        info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
        uuid=${info%,*}
        test "${info#*,}" -gt 3500
        echo "$(date -u) $ds $seed $gpu $info" >> jobs.txt
        CUDA_VISIBLE_DEVICES="$uuid" "$py" history_run.py train "$ds" "$seed" >logs/${ds}_$seed 2>&1 &
        sleep 2
    done
done
wait
for ds in iemocap meld; do
    CUDA_VISIBLE_DEVICES="" "$py" history_run.py verify "$ds" 0 1 42 >logs/check_$ds 2>&1 &
done
wait
