set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
$py -m pip freeze > environment.txt
sha256sum *.py *.sh > hashes
for mode in E4 E5; do
  for s in 0 1 42; do
    d=iemocap_${mode}_$s
    mkdir -p "$d/runs"
    (cd "$d"
     ln -s ../../O2_KDHigh_20261213/iemocap/{base,code,source_commit.txt} .
     if [ "$s" = 0 ]; then
       PYTHONPATH=code "$py" ../fixed.py iemocap "$mode" "$s" prepare
     else
       cp ../iemocap_${mode}_0/iemocap.{pt,json} .
     fi
     touch ready)
  done
done
touch prep_done
"$py" launch.py fixed > queue.log 2>&1
