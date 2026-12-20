set -eu
py=/data2/yb/reproduction_envs/s0/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$PWD/../O2_KDHigh_20261213/meld/code
cp ../O2_Candidate_20261214/{kd,candidate}.py .
sha256sum *.py > hashes
$py -m pip freeze > environment.txt
for s in 0 1 42; do
 d=meld_K7_$s
 mkdir "$d"
 cp -P ../O2_Candidate_20261214/meld_K4_$s/{base,code,source_commit.txt} "$d/"
 nvidia-smi -i 0 --query-gpu=uuid,memory.free,utilization.gpu --format=csv
 export CUDA_VISIBLE_DEVICES=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45
 test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
 test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 5000
 (cd "$d"; $py ../meld_match.py "$s" && $py ../candidate.py meld K7 "$s" train && $py ../candidate.py meld K7 "$s" verify && touch verified) >"$d/log" 2>&1 &
 echo "$s $!"
done
wait
