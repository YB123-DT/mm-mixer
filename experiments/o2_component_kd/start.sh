set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum *.py *.sh code/dialogue_mixer/model.py >manifest
/data2/yb/reproduction_envs/s0/bin/python -u launch.py >queue 2>&1
