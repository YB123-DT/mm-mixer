#!/bin/bash
set -eu
export PYTHONPATH="$PWD/code" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
while tmux has-session -t kdcount13 2>/dev/null; do sleep 5; done
grep -qx complete teacher.log
sha256sum -c manifest.txt
sha256sum count_cache.py count_launch.sh >>manifest.txt
CUDA_VISIBLE_DEVICES="" "$py" count_cache.py
(cd T5 && CUDA_VISIBLE_DEVICES="" "$py" ../kd.py check meld 0)
pids=()
for pair in P01:0 P02:1 P12:2 Q43:2 Q44:3 T5:3; do
    group=${pair%:*}
    gpu=${pair#*:}
    for seed in 0 1 42; do
        (
            name=${group}_$seed
            info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
            test "${info#*,}" -gt 3000
            echo "$(date -u) $name $gpu $info pid=$BASHPID" >>jobs.txt
            cd "$group"
            CUDA_VISIBLE_DEVICES="${info%,*}" "$py" ../kd.py train meld "$seed" >../logs/$name 2>&1
            CUDA_VISIBLE_DEVICES="" "$py" ../kd.py verify meld "$seed" >../logs/check_$name 2>&1
        ) &
        pids+=("$!")
        sleep 3
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo complete
