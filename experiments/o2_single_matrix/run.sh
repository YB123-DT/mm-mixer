set -eu
py=/data2/yb/reproduction_envs/s0/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 AXIS_MODE=baseline
"$py" -m pip freeze >env.txt
sha256sum *.py *.sh ../O2_KDHigh_20261213/{iemocap,meld}/kd.py > hashes
for ds in iemocap meld; do
 CUDA_VISIBLE_DEVICES='' "$py" matrix.py "$ds" prepare >"$ds.meta"
done
run(){
 local gpu=$1 uid=$2 ds=$3
 shift 3
 for t in "$@"; do
  for s in 0 1 42;do
   test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$uid"
   test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4400
   CUDA_VISIBLE_DEVICES="$uid" "$py" -u matrix.py "$ds" "$t" "$s" >"$ds/$t/$s.log" 2>&1 &
   echo "$gpu $ds $t $s $!"
   ids="$ids $!"
  done
 done
}
ids=""
run 0 GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45 meld 1 42
run 3 GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a meld 43 44
old="$ids"; ids=""
run 1 GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049 iemocap 1 42
for p in $ids;do wait "$p";done
ids=""
run 1 GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049 iemocap 43 44
for p in $ids;do wait "$p";done
for p in $old;do wait "$p";done
touch complete
