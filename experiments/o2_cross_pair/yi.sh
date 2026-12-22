set -eu
export PYTHONPATH=deps CUDA_VISIBLE_DEVICES=GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e OMP_NUM_THREADS=2 USE_TF=0
test $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 24000
for m in yi;do
(cd "$m"; cp ../../PairQwen1222/*.json .; cp ../names.py .; sha256sum *.json names.py > manifest
nohup bash -c "~/anaconda3/envs/emotion_qwen/bin/python -u names.py $m; echo \$? > status" </dev/null >log 2>&1 &
echo "$m $!")
done
