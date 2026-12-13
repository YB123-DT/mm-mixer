#!/usr/bin/env bash
set -eu
export PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
sha256sum axis.py axis_run.py speaker_state.py axis_launch.sh > manifest.txt
worker() {
    local gpu=$1 seed=$2 ds=$3 variant name info uuid
    for variant in W2 W3; do
            name=${variant}_${ds}_$seed
            while true; do
                info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
                uuid=${info%,*}
                if test "${info#*,}" -gt 4200; then break; fi
                sleep 15
            done
            echo "$(date -u) $name $gpu $info pid=$BASHPID" >> jobs.txt
            CUDA_VISIBLE_DEVICES="$uuid" "$py" axis_run.py train "$ds" "$variant" "$seed" >logs/$name 2>&1
            CUDA_VISIBLE_DEVICES="" "$py" axis_run.py verify "$ds" "$variant" "$seed" >logs/check_$name 2>&1
    done
}
pids=()
for seed in 0 1 42; do
    for gpu in 2 3; do
        if [ "$gpu" = 2 ]; then ds=iemocap; else ds=meld; fi
        worker "$gpu" "$seed" "$ds" &
        pids+=("$!")
        sleep 3
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo complete
