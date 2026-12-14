set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
$py -m pip freeze > environment.txt
sha256sum *.py *.sh > hashes
ln -s ../O2_M3E_20261214/{experiments,f4.pt} .
"$py" conditional.py prepare
for m in all gate random; do
  (cd iemocap_${m}_0; PYTHONPATH=code "$py" ../conditional.py iemocap "$m" 0 check)
done
"$py" launch.py conditional >queue.log 2>&1
