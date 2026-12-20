set -eu
source ../O2_ContextRival_1217/env.sh
export PYTHONPATH=code CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45
src=../O2_AssignInd1220
cp -r "$src"/{code,source_commit.txt,base.json,cache.py} .
cp "$src/objective.py" pairing.py
sed 's/arm in (1,2)/arm in (1,2,3)/' "$src/train.py" > train.py
"$py" objective.py
sha256sum *.py *.sh base.json code/dialogue_mixer/*.py > hashes
"$py" -m pip freeze >env.txt
run(){
 test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4500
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
arm 3 & q=$!
wait "$p";wait "$q"
touch complete
