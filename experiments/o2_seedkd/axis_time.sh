#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/code" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
run(){
    local uuid free
    read -r uuid free < <(nvidia-smi -i "$1" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ,)
    ((free>4000))
    echo "$2 $uuid $free"
    CUDA_VISIBLE_DEVICES=$uuid /data2/yb/reproduction_envs/s0/bin/python -m experiments.o2_seedkd."${REPLAY:-axis_time}" "$2" >"$2.log" 2>&1
}
run 0 iemocap & a=$!
run 1 meld & b=$!
run 3 f1 & c=$!
sleep 2
run 3 f4 & d=$!
failed=0
for pid in "$a" "$b" "$c" "$d"; do wait "$pid" || failed=1; done
exit "$failed"
