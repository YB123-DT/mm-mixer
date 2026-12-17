set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
export CUDA_VISIBLE_DEVICES=''
$py fit.py
$py -m pip freeze >environment.txt
sha256sum *.py *.sh *.pt >hashes
for ds in iemocap meld f4; do
 if [ "$ds" = f4 ];then gpu=6; else gpu=2;fi
 uuid=$(nvidia-smi -i $gpu --query-gpu=uuid --format=csv,noheader)
 case "$uuid" in GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4|GPU-e4cafb17-818e-216a-b94a-7440063a9153) ;; *) exit 1;; esac
 for s in 0 1 42;do
   d=${ds}_$s
   mkdir "$d"
   (cd "$d"
    src=../../O2_KDHigh_20261213/$ds
    if [ "$ds" != f4 ];then
      ln -s "$src/base" .
      cp -rL "$src/code" .
      cp "$src/kd.py" "$src/T1_A1/$ds.pt" "$src/T1_A1/$ds.json" .
    else
      cp -rL ../../O2_M3ED_F4Peak_20261214/experiments .
    fi
    export PYTHONPATH=$PWD:$PWD/code CUDA_VISIBLE_DEVICES=$uuid
    echo "$ds $s $gpu $uuid"
    $py -u ../fit.py "$ds" "$s") >"$d.log" 2>&1 &
 done
done
wait
