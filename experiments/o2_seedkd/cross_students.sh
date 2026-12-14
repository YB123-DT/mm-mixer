#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD/code"
P=/data2/yb/reproduction_envs/s0/bin/python
while tmux has-session -t '=stageCT' 2>/dev/null; do sleep 5; done
test "$(cat teacher_exit)" = 0
jobs=()
for d in meld f1 f4; do
    read -r uuid free < <(nvidia-smi -i 3 --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ,)
    (( free>3000 ))
    CUDA_VISIBLE_DEVICES=$uuid "$P" -m experiments.o2_seedkd.cross_report prepare "$d"
    for e in 5 10 20 30 50; do jobs+=("$d $e"); done
done
bash experiments/o2_seedkd/cross_jobs.sh "${jobs[@]}"
for d in meld f1 f4; do
    CUDA_VISIBLE_DEVICES='' "$P" -m experiments.o2_seedkd.cross_report report "$d"
done
