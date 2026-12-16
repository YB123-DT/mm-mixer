#!/bin/bash
# Start equivalent accelerated Ada2I after the corresponding graph-model queue.
set -euo pipefail
source env.sh
case "$1" in
    2) pid=3967974; seeds=(0 1);;
    7) pid=3970078; seeds=(42);;
    *) exit 1;;
esac
while [[ -d /proc/$pid ]]; do sleep 15; done
for seed in "${seeds[@]}"; do
    [[ ! -e fast/ada2i_$seed ]]
    while (( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) < 2200 )); do sleep 15; done
    nvidia-smi -i "$1" --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
    uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
    tmux new -ds "fast_ada2i_$seed" "source env.sh; CUDA_VISIBLE_DEVICES=$uuid $PY -u extra_fast.py $seed >ada2i.$seed.fast.log 2>&1"
    sleep 12
done
