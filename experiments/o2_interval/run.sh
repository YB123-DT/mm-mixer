set -eu
py=/data2/yb/reproduction_envs/s0/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AXIS_MODE=baseline
"$py" -m pip freeze >env.txt
sha256sum interval.py run.sh *.pt ../O2_KDHigh_20261213/{iemocap,meld}/kd.py > hashes
ids=""
launch(){
 local gpu=$1 ds=$2 mode=$3
 case $gpu in 0|1|3|6) ;; *) exit 1;; esac
 local uid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
 for s in 0 1 42; do
  test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 5500
  test ! -e "$ds/$mode/$s"
  CUDA_VISIBLE_DEVICES="$uid" "$py" -u interval.py "$ds" "$mode" "$s" >"$ds-$mode-$s.log" 2>&1 &
  echo "$gpu $uid $ds $mode $s $!"
  ids="$ids $!"
 done
}
launch 3 iemocap interval
launch 3 iemocap middle
launch 0 meld interval
launch 1 meld middle
rc=0
for p in $ids;do wait "$p" || rc=1;done
test "$rc" = 0
touch complete
