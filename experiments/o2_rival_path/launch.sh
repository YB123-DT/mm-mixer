set -eu
. ./env.sh
export PYTHONPATH=.
card=$1
ds=$2
shift 2
case $card in 0|1|3) ;; *) exit 1;; esac
uid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
for group in "$@";do
 ids=""
 for s in 0 1 42;do
   name=${ds}_${group}_$s
   test ! -e "$name"
   while [ "$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 2700 ];do sleep 10;done
   test "$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)" = "$uid"
   CUDA_VISIBLE_DEVICES="$uid" "$py" -u train_path.py "$ds" "$group" "$s" >"$name.log" 2>&1 &
   ids="$ids $!"
   echo "$card $uid $name $!"
 done
 rc=0
 for p in $ids;do wait "$p" || rc=1; done
 test "$rc" = 0
done
touch "$ds.done"
