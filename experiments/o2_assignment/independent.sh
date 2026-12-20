set -eu
source ../O2_ContextRival_1217/env.sh
export PYTHONPATH=code CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45
cp -r ../O2_Assign1220/{code,base.json,source_commit.txt,objective.py} .
sed -e 's/seeds=\[0,1,42\].*/seeds=[seed]/' -e '/^if role==.teacher.:$/,+3{ /torch.manual_seed(2025)/d; /np.random.seed(2025)/d; /random.seed(2025)/d; }' ../O2_Assign1220/train.py | sed '/^if role==.teacher.:$/d' | sed '/^    cache={}$/,$d' > train.py
echo "(path/'verified').touch()" >> train.py
sha256sum *.py *.sh base.json code/dialogue_mixer/*.py > hashes
"$py" -m pip freeze >env.txt
run(){
 test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 5500 ];do sleep 15;done
 "$py" train.py "$@" >"$1_$2_$3.log" 2>&1
}
for role in teacher student; do
 for a in 1 2; do
  pids=""
  for s in 0 1 42; do
   run "$role" "$a" "$s" &
   pids="$pids $!"
  done
  echo "$role $a $pids"
  for p in $pids; do wait "$p"; done
  if test "$role" = teacher; then "$py" cache.py "$a"; fi
 done
done
touch complete
