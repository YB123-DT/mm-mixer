set -eu
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AXIS_MODE=baseline PYTHONPATH=../MM_Mixer_O2General_20261212/code
for ds in iemocap f4;do
/data2/yb/reproduction_envs/s0/bin/python replay.py "$ds" >"$ds.log" 2>&1 || tail "$ds.log"
done
