set -eu
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 OMP_NUM_THREADS=2 USE_TF=0
test $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 24000
for m in llama qwen;do
(cd "$m"; cp ../../PairQwen1222/*.json .; cp ../names.py .; sha256sum *.json names.py > manifest
nohup bash -c "~/anaconda3/envs/emotion_qwen/bin/python -u names.py $m; echo \$? > status" </dev/null >log 2>&1 &
echo "$m $!")
done
