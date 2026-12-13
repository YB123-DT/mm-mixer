#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/code:$PWD"
P=/data2/yb/reproduction_envs/s0/bin/python
export CUDA_VISIBLE_DEVICES=''
gpu() {
    local id=$1 limit=$2 uuid free busy
    [[ "$id" =~ ^[0123]$ ]]
    while true; do
        read -r uuid free busy < <(nvidia-smi -i "$id" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
        if ((free>limit)); then
            echo "$id $uuid $free $busy $(date -u)" >&2
            echo "$uuid"
            return
        fi
        sleep 60
    done
}
team_run() {
    local group=$1 id=$2
    shift 2
    "$P" teams.py prepare "$group" "$1"
    for s in "$@"; do
        device=$(gpu "$id" 3200)
        CUDA_VISIBLE_DEVICES=$device "$P" -u teams.py train "$group" "$s" > "$group/train$s.log" 2>&1
        "$P" teams.py verify "$group" "$s"
        touch "$group/verified$s"
    done
}
case "$1" in
solo)
    for s in 0 1 42; do team_run "s$s" 1 "$s"; done ;;
mixed)
    while tmux has-session -t '=heterocss' 2>/dev/null; do sleep 60; done
    grep -q '^epoch: 100,' css/teacher.log
    (cd css; export PYTHONPATH=.; device=$(gpu 2 6000)
     CUDA_VISIBLE_DEVICES=$device "$P" -u ../native.py export >export.log 2>&1)
    (cd css; export PYTHONPATH=.; device=$(gpu 2 6000)
     CUDA_VISIBLE_DEVICES=$device "$P" -u ../native.py train >student.log 2>&1) & css=$!
    team_run A 1 0 1 42 & a=$!
    team_run B 0 0 1 42 & b=$!
    team_run C 3 0 1 42 & c=$!
    for pid in "$a" "$b" "$c" "$css"; do wait "$pid"; done ;;
esac
echo complete
