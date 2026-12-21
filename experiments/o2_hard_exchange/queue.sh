set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AXIS_MODE=baseline
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4
py=/data2/yb/reproduction_envs/s0/bin/python
"$py" -m pip freeze >environment.txt
sha256sum train_pair.py queue.sh ../O2_KDHigh_20261213/iemocap/kd.py ../O2_ContextRival_1217/diag.pt >hashes
for s in "$@";do
 test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 nvidia-smi -i 2 --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
 test "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 5000
 "$py" -u train_pair.py "$s" >"$s.log" 2>&1 &
 echo "$s $!"
done
wait
for s in "$@";do test -f "$s/verified";done
