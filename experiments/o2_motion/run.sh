set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/code
py=/data2/yb/reproduction_envs/s0/bin/python
sha256sum *.py *.sh *.pt *.bank code/dialogue_mixer/*.py > hashes
$py -m pip freeze >environment.txt
$py check.py
gpu=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
test "$gpu" = GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a
export CUDA_VISIBLE_DEVICES=$gpu
for seed in 0 1 42; do
 $py -u motion.py $seed >seed$seed.log 2>&1 &
done
wait
