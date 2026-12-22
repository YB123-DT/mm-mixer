set -e
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 OMP_NUM_THREADS=2
test $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 24576
sha256sum *.json *.py launch.sh /data2/yb/models/Qwen2.5-7B-Instruct/config.json >manifest
nohup bash -c '~/anaconda3/envs/emotion_qwen/bin/python -u qinfer.py; echo $? > status' >log 2>&1 </dev/null &
echo $!
