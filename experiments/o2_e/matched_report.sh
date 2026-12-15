set -eu
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=iemocap_K7_0/code:../O2_M3E_20261214
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for job in ../O2_Shuffle_20261214/{iemocap,f4}_{K4,K6}_{0,1,42}; do
    test -L "${job##*/}" || ln -s "$(realpath "$job")" .
done
/data2/yb/reproduction_envs/s0/bin/python shuffle_report.py matched
