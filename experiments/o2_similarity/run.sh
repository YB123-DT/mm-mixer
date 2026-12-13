set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4000
mkdir cache
python -c 'import torch,sys;print(sys.version,torch.__version__,torch.version.cuda)'
for f in General_20261212 Diff_20261212 EdgeCV_20261212 EdgeCV_20261212_Audio; do
    python extract.py "$f"
done
