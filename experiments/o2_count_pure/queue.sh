set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AXIS_MODE=baseline
export CUDA_VISIBLE_DEVICES=GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e
py=/data2/yb/reproduction_envs/s0/bin/python
for group in "$@";do
 ds=${group%/*}
 mode=${group#*/}
 for seed in 0 1 42;do
  test "$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
  nvidia-smi -i 7 --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
  test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 5000
  "$py" -u count.py "$ds" "$mode" "$seed" >"$group/$seed.log" 2>&1 &
  echo "$group $seed $!"
 done
 wait
 for seed in 0 1 42;do test -f "$group/$seed/verified";done
done
