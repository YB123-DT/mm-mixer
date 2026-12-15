set -eu
export PYTHONPATH=../O2_Matched_20261215/iemocap_K7_0/code:../O2_M3E_20261214
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
gpu=${1:-2}
case "$gpu" in 0|1|2|3|5|6|7) ;; *) exit 1;; esac
nvidia-smi -i "$gpu" --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
/data2/yb/reproduction_envs/s0/bin/python correction.py "${@:2}"
