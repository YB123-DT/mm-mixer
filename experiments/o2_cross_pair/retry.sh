set -eu
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 OMP_NUM_THREADS=2 USE_TF=0
until test -e label/status; do sleep 5; done
until test $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 23000; do sleep 5; done
cd official1200
cp ../official/{*.json,names.py} .
sha256sum *.json *.py >manifest
~/anaconda3/envs/emotion_qwen/bin/python -u decode.py official >log 2>&1
echo 0 >status
