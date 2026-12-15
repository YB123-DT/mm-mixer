#!/usr/bin/env bash
set -euo pipefail
. ./env.sh
export PYTHONPATH=.
card=$1
shift
[[ $card =~ ^[567]$ ]]
for spec in "$@"; do
    ds=${spec%_*}
    view=${spec#*_}
    test -f "${spec}_check/verified"
    for role in teacher 0 1 42; do
        job=${spec}_$role
        if [[ -f $job/verified ]]; then continue; fi
        [[ $view != tv || $role != teacher ]]
        test ! -e "$job"
        sha256sum -c --quiet snapshot.sha
        while true; do
            read -r uuid free util < <(nvidia-smi -i "$card" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
            [[ $uuid == GPU-* ]]
            if ((free>5500 && util<96)); then break; fi
            sleep 12
        done
        CUDA_VISIBLE_DEVICES="$uuid" "$py" -u three.py "$ds" "$view" "$role" > "$job.log" 2>&1 &
        pid=$!
        echo "$(date -u) $job $card $uuid $pid"
        wait "$pid"
        test -f "$job/verified"
        echo "$(date -u) verified $job"
    done
done
