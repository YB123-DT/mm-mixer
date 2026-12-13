#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for ds in iemocap meld; do
    (
        for seed in 0 1 42; do
            dir=runs/W4/${ds}_O2_seed$seed
            until test -s "$dir/audit.json"; do
                tmux has-session -t o2gate13 || test -s "$dir/audit.json" || exit 1
                sleep 5
            done
            /data2/yb/reproduction_envs/s0/bin/python gate_replay.py "$ds" "$seed"
        done
    ) > logs/gate_$ds 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo verified
