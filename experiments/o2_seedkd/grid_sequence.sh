#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 PYTHONPATH=code GRID_EXTEND=1
py=/data2/yb/reproduction_envs/s0/bin/python
for ds in iemocap meld; do
    (
        export GRID_DATASET="$ds"
        cd "$ds"
        echo "$(date -u) $ds start"
        "$py" grid_launch.py >controller.log 2>&1
        "$py" grid_report.py >report.log 2>&1
        echo "$(date -u) $ds verified"
    )
done
