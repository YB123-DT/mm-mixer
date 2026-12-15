#!/usr/bin/env bash
set -euo pipefail
. ./env.sh
export PYTHONPATH=.
sha256sum --check --quiet training.sha
"$py" -m unittest -q test_transfer

# Reserve two caller-specified, distinct host cards. One lane per feature set.
gpu() {
    local index=$1 id free util
    [[ "$index" =~ ^[0123567]$ ]] || return 2
    read -r id free util < <(nvidia-smi -i "$index" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    [[ "$id" == GPU-* ]] || return 3
    if ((free < 5000 || util > 92)); then return 1; fi
    echo "$id"
}

lane() {
    local ds=$1 card=$2 uid mode seed name pid failed=0
    local -a pids=()
    if [[ ! -f $ds.ready ]]; then
        until uid=$(gpu "$card"); do sleep 5; done
        echo "$(date -u) $ds prepare $card $uid"
        CUDA_VISIBLE_DEVICES=$uid "$py" transfer.py prepare "$ds" >"$ds.prepare.log" 2>&1 || return 1
        touch "$ds.ready"
    fi
    for mode in mix mask; do
        for seed in 0 1 42; do
            name=$ds'_'$mode'_'$seed
            if [[ -f $name/verified ]]; then continue; fi
            if [[ -e $name ]]; then echo "Incomplete $name"; return 1; fi
            if ((${#pids[@]} >= 2)); then
                wait "${pids[0]}" || failed=1
                pids=("${pids[@]:1}")
            fi
            if ((failed)); then break; fi
            until uid=$(gpu "$card"); do sleep 5; done
            CUDA_VISIBLE_DEVICES=$uid "$py" transfer.py train "$ds" "$mode" "$seed" >"$name.log" 2>&1 &
            pid=$!
            pids+=("$pid")
            echo "$(date -u) $name $card $uid $pid"
            sleep 3
        done
        if ((failed)); then break; fi
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0))
}

[[ "$1" != "$2" && "$1$2" =~ ^[0123567]{2}$ ]]
lane f4 "$1" & a=$!
lane f1 "$2" & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
test "$(find . -name verified | wc -l)" = 12
exit "$status"
