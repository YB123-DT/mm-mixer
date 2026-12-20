set -eu
source ../O2_ContextRival_1217/env.sh
export PYTHONPATH=code CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45
cp -r ../O2_JointPeak1219/{code,base.json,source_commit.txt} .
sed 's/arm in (0,3)/arm in (1,2)/;s/objective(z,y,arm)/objective(z,y,arm,b)/;s/^            torch.save(m.state/                torch.save(m.state/;s/{s}_{ep}.pt/{s}_best.pt/;s/{s}_{epochs\[s\]}.pt/{s}_best.pt/' ../O2_JointPeak1219/joint_peak.py >train.py
"$py" objective.py
sha256sum *.py *.sh base.json code/dialogue_mixer/*.py > hashes
"$py" -m pip freeze >env.txt
run(){
 test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 6500 ];do sleep 15;done
 "$py" train.py "$@" >"$1_$2_$3.log" 2>&1
}
run teacher 1 0 & p=$!
run teacher 2 0 & q=$!
echo teachers $p $q
wait "$p";wait "$q"
for s in 0 1 42; do
 run student 1 "$s" & p=$!
 run student 2 "$s" & q=$!
 echo students "$s" $p $q
 wait "$p"; wait "$q"
done
touch complete
