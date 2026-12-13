#!/usr/bin/env bash
set -eu
export PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
test "$(find runs -name audit.json|wc -l)" -eq 9
sha256sum -c manifest.txt
sha256sum finish_meld.sh >>manifest.txt
pids=()
for seed in 0 1 42; do
    (
        name=W3_meld_$seed
        info=$(nvidia-smi -i 1 --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
        uuid=${info%,*}
        test "$uuid" = GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049
        test "${info#*,}" -gt 3500
        echo "$(date -u) $name 1 $info pid=$BASHPID" >> jobs.txt
        CUDA_VISIBLE_DEVICES="$uuid" "$py" axis_run.py train meld W3 "$seed" >logs/$name 2>&1
        CUDA_VISIBLE_DEVICES="" "$py" axis_run.py verify meld W3 "$seed" >logs/check_$name 2>&1
    ) &
    pids+=("$!")
    sleep 4
done
for pid in "${pids[@]}"; do wait "$pid"; done
test "$(find runs -name audit.json|wc -l)" -eq 12
echo complete >>controller.log
