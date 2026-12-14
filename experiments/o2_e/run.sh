set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
$py -m pip freeze > environment.txt
sha256sum *.py *.sh > hashes
for ds in iemocap meld; do
  src=../../O2_KDHigh_20261213/$ds
  if [ ! -s "$ds/$ds.bank" ]; then
  mkdir -p "$ds"
  (cd "$ds"; ln -s "$src"/{base,code} .; PYTHONPATH=code "$py" ../study.py "$ds" E1 0 prepare)
  fi
  for seed in 0 1 42; do
    for mode in E1 E2 E3; do
      name=${ds}_${mode}_${seed}
      mkdir -p "$name/runs"
      (cd "$name"
       ln -s "$src"/{base,code,source_commit.txt} "$src/T1_A1/$ds.pt" "../$ds/$ds.bank" .
       cp "$src/T1_A1/$ds.json" .
       if [ "$seed" = 0 ]; then
          PYTHONPATH=code "$py" ../study.py "$ds" "$mode" 0 check
       else
          cp "../${ds}_${mode}_0/$ds.json" .
       fi
       touch ready)
    done
  done
done
touch prep_done
"$py" launch.py > queue.log 2>&1
