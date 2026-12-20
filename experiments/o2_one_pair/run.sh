set -eu
source ../O2_ContextRival_1217/env.sh
case "$1" in
 iemocap) src=../O2_AssignInd1220; gpu=1; uid=GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049;;
 meld) src=../O2_AssignM1220; gpu=0; uid=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45;;
 *) exit 1;;
esac
mkdir "$1"
cd "$1"
export CUDA_VISIBLE_DEVICES="$uid" PYTHONPATH=code
src=../$src
cp -r "$src"/{train.py,code,base.json,objective.py,source_commit.txt} .
sed 's/for s in \[0,1,42\]:/for s in [0]:/' "$src/cache.py" > cache.py
grep -F 'for s in [0]:' cache.py
"$py" -m pip freeze >env.txt
for a in 1 2;do
 cp -r "$src/teacher_${a}_0" .
 "$py" cache.py "$a"
done
sha256sum *.py ../*.sh code/dialogue_mixer/*.py base.json teacher*/0_best.pt > hashes
pids=""
for a in 1 2;do
 for s in 0 1 42;do
  test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$uid"
  test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4500
  "$py" train.py student "$a" "$s" >"student_${a}_$s.log" 2>&1 &
  echo "$a $s $!"
  pids="$pids $!"
 done
done
for p in $pids; do wait "$p"; done
touch complete
