#!/usr/bin/env bash
set -euo pipefail
. ./env.sh
export PYTHONPATH=.
ds=$1
card=$2
group=$3
[[ "$card" =~ ^[0123567]$ ]]
for seed in 0 1 42; do
    job=${ds}_${group}_$seed
    [[ ! -f $job/verified.json ]] || continue
    test ! -e "$job"
    sha256sum -c --quiet snapshot.sha
    while true; do
        read -r id free util < <(nvidia-smi -i "$card" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ',')
        [[ $id == GPU-* ]]
        if ((free>5000 && util<100)); then break; fi
        sleep 8
    done
    CUDA_VISIBLE_DEVICES=$id "$py" -u phase.py "$ds" "$group" "$seed" > "$job.log" 2>&1 &
    pid=$!
    echo "$(date -u) $job $card $id $pid"
    wait "$pid"
    test -f "$job/verified.json"
    echo "$(date -u) verified $job"
done
