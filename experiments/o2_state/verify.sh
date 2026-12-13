#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for ds in iemocap meld; do
    (
        for seed in 0 1 42; do
            dir=runs/${ds}_O2_seed$seed
            until test -s "$dir/status.json"; do
                tmux has-session -t o2state13 || test -s "$dir/status.json" || exit 1
                sleep 5
            done
            /data2/yb/reproduction_envs/s0/bin/python run.py verify "$ds" "$seed"
        done
    ) > logs/verify_$ds 2>&1 &
    if [ "$ds" = iemocap ]; then first=$!; else second=$!; fi
done
wait "$first"
wait "$second"
echo verified
