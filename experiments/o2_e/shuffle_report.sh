set -eu
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=iemocap_K6_0/code:../O2_M3E_20261214
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in K4 K5; do
    for seed in 0 1 42; do
        job=iemocap_${mode}_${seed}
        test -L "$job" || ln -s "../O2_Candidate_20261214/$job" "$job"
    done
done
/data2/yb/reproduction_envs/s0/bin/python shuffle_report.py
