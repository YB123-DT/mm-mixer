#!/usr/bin/env bash
set -eu
export PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
sha256sum run.py speaker_state.py launch.sh > manifest.txt
pids=()
for seed in 0 1 42; do
    for ds in iemocap meld; do
        gpu=2
        if [ "$ds" = meld ]; then gpu=3; fi
        info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
        uuid=${info%,*}
        test "${info#*,}" -gt 4300
        CUDA_VISIBLE_DEVICES="$uuid" "$py" run.py train "$ds" "$seed" >logs/${ds}_$seed 2>&1 &
        pids+=("$!")
        echo "$(date -u) $ds $seed $gpu $info pid=$!" >> jobs.txt
        sleep 4
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo complete
