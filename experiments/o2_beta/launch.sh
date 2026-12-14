#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
lane(){
  local gpu=$1 i=$2
  while (( i<18 )); do
    ds=iemocap
    if (( i>=9 )); then ds=meld; fi
    mode=B$((2+i%3))
    seeds=(0 1 42)
    seed=${seeds[$((i/3%3))]}
    name=${ds}_${mode}_${seed}
    while true; do
      read -r uuid mem util <<< "$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ',')"
      if (( mem>5000 && util<92 )); then break; fi
      sleep 10
    done
    export PYTHONPATH=$PWD/$ds/code
    echo "$(date -u) $name $gpu $uuid $mem $util $BASHPID"
    CUDA_VISIBLE_DEVICES=$uuid "$py" beta.py "$ds" "$mode" "$seed" train >"$name.log" 2>&1
    CUDA_VISIBLE_DEVICES='' "$py" beta.py "$ds" "$mode" "$seed" verify >>"$name.log" 2>&1
    touch "$name.verified"
    i=$((i+6))
  done
}
lanes=(3 2 1 0 3 2)
pids=()
for i in {0..5}; do
  lane "${lanes[$i]}" "$i" &
  pids+=("$!")
  sleep 2
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
