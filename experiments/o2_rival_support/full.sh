set -eu
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
"$py" -m pip freeze > environment.txt
sha256sum *.py *.sh > hashes
ln -s ../O2_M3E_20261214/{experiments,f4.pt} .
"$py" full.py "$@"
(cd iemocap_${1}_0 && PYTHONPATH=code "$py" ../conditional.py iemocap "$1" 0 check)
"$py" launch.py support "$@" >queue.log 2>&1
"$py" competition_report.py >scores.txt
PYTHONPATH=iemocap_${1}_0/code:../O2_M3E_20261214 "$py" shuffle_report.py support "$@" >audit.log
