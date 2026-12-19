set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AXIS_MODE=baseline
py=/data2/yb/reproduction_envs/s0/bin/python
case "$1" in
 0) export CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45;;
 1) export CUDA_VISIBLE_DEVICES=GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049;;
 *) exit 1;;
esac
test "$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
"$py" -c 'import torch;print(torch.ones(1).cuda())'
"$py" allocation.py
for s in 0 1 42; do
  nvidia-smi -i "$1" --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
  test "$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 10000
  test ! -e "$2/$3/$s"
  "$py" -u train.py "$2" "$3" "$s" >"$2-$3-$s.log" 2>&1 &
  echo "$s $!"
done
wait
for s in 0 1 42; do test -f "$2/$3/$s/verified"; done
