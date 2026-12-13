#!/bin/bash
set -eu
py=/data2/yb/reproduction_envs/s0/bin/python
export PYTHONPATH="$PWD/code" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum kd.py count_teacher.py count_teacher.sh >manifest.txt
pids=()
for seed in 43 44; do
    (
        info=$(nvidia-smi -i 2 --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
        test "${info#*,}" -gt 3500
        echo "$(date -u) teacher $seed 2 $info pid=$BASHPID" >>jobs.txt
        CUDA_VISIBLE_DEVICES="${info%,*}" "$py" count_teacher.py "$seed" fit >logs/teacher_$seed 2>&1
        mkdir "s$seed"
        cd "s$seed"
        ln -s ../{base,code} .
        CUDA_VISIBLE_DEVICES="" "$py" ../count_teacher.py "$seed" check >../logs/replay_$seed 2>&1
    ) &
    pids+=("$!")
    sleep 3
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo complete
