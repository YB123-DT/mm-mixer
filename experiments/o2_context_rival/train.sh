set -eu
source env.sh
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
grep -qx verified prep.log
"$py" -m pip freeze >environment.txt
sha256sum run.py train.sh env.sh ../O2_KDHigh_20261213/iemocap/kd.py > hashes
for s in 0 1 42;do
  nvidia-smi -i 2 --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
  test "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 5000
  "$py" -u run.py student "$s" >"$s.log" 2>&1 &
  echo "$s $!"
done
wait
for s in 0 1 42;do test -f "$s/verified";done
