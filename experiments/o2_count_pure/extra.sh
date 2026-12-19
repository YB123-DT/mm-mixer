set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AXIS_MODE=baseline
export CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45
py=/data2/yb/reproduction_envs/s0/bin/python
for group in "$@";do
 ds=${group%/*}
 mode=${group#*/}
 for seed in 0 1 42;do
  test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
  nvidia-smi -i 0 --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
  test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 3400
  if [ -f "$group/$seed.log" ];then continue;fi
  "$py" -u count.py "$ds" "$mode" "$seed" >"$group/$seed.log" 2>&1 &
  echo "$group $seed $!"
 done
 wait
 if [ "$mode" = 5 ];then while ! test -f meld/5/0/verified; do sleep 5;done;fi
 for seed in 0 1 42;do test -f "$group/$seed/verified";done
done
