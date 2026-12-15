set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
$py -m pip freeze > environment.txt
sha256sum *.py *.sh > hashes
ln -s ../O2_M3E_20261214/{experiments,f4.pt} .
mode=K6
if [ "${1:-}" = matched ]; then mode=K7; fi
"$py" shuffle.py "$@"
(cd iemocap_${mode}_0 && PYTHONPATH=code "$py" ../conditional.py iemocap "$mode" 0 check)
"$py" launch.py "${1:-shuffle}" >queue.log 2>&1
