set -eu
source ../O2_ContextRival_1217/env.sh
export CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45 PYTHONPATH=code
src=../O2_KDHigh_20261213/meld
cp -r "$src"/{code,source_commit.txt} .
cp "$src"/base/meld_O2_seed0/config.json base.json
sed -e 's/iemocap/meld/g;s/100/50/g;s/range(1,101)/range(1,51)/;s/ and len(test)==31//;s/==1623/==2610/;s/assert n==5810/assert n==sum(len(row["labels"]) for row in data)/;s/^assert len(set(ids)).*/assert not set(ids).intersection(cfg["test_dialogue_ids"])/' ../O2_AssignInd1220/train.py | sed 's/assert n==sum(len(row\["labels"\]) for row in data)/assert n==ntrain/; /assert data.dialogue_ids==ids/a ntrain=sum(len(data[k]["labels"]) for k in range(len(data)))' > train.py
sed 's/iemocap/meld/g' ../O2_AssignInd1220/cache.py > cache.py
sha256sum *.py *.sh base.json code/dialogue_mixer/*.py > hashes
"$py" -m pip freeze >env.txt
run(){
 test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4800
 "$py" train.py "$@" >"$1_$2_$3.log" 2>&1
}
arm(){
 for role in teacher student;do
  pids=""
  for s in 0 1 42;do
   run "$role" "$1" "$s" &
   pids="$pids $!"
  done
  echo "$role $1 $pids"
  for p in $pids;do wait "$p";done
  if test "$role" = teacher;then "$py" cache.py "$1";fi
 done
}
arm 1 & p=$!
arm 2 & q=$!
wait "$p";wait "$q"
touch complete
