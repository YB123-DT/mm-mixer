#!/usr/bin/env bash
set -euo pipefail
. ./env.sh
export PYTHONPATH=.
ds=$1
card=$2
[[ "$card" =~ ^[567]$ && -f ${ds}_check_1/verified ]]
for task in teacher_1 teacher_42 student_0 student_1 student_42; do
    job=${ds}_$task
    [[ ! -f $job/verified ]] || continue
    [[ ! -e $job ]]
    sha256sum -c --quiet snapshot.sha
    while true; do
        read -r id free util < <(nvidia-smi -i "$card" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
        [[ $id == GPU-* ]]
        if ((free>6000 && util<96)); then break; fi
        sleep 15
    done
    CUDA_VISIBLE_DEVICES="$id" "$py" -u run_gain.py "$ds" "${task%_*}" "${task#*_}" > "$job.log" 2>&1 &
    pid=$!
    echo "$(date -u) $job $card $id $pid"
    wait "$pid"
    test -f "$job/verified"
    echo "$(date -u) verified $job"
done
