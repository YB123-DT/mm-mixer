set -eu
export PYTHONPATH=../O2_KDViews_20261214 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ds in f4 f1 iemocap meld; do
 /data2/yb/reproduction_envs/s0/bin/python evidence.py "$ds" > "$ds.log" 2>&1 &
done
wait
