set -eu
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum probe.py run.sh
python -c 'import torch,sys,sklearn; print(sys.version,torch.__version__,torch.version.cuda,sklearn.__version__)'
python -u probe.py
