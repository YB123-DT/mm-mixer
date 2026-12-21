set -eu
export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
for n in cdcp sdt css dialoguernn; do
 (for d in f4 iemocap;do
 if [[ $d:$n == f4:dialoguernn || $d:$n == iemocap:css ]];then continue;fi
 $py -u infer.py "$d" "$n" > "$d.$n.log" 2>&1 || echo failed "$d" "$n"
 done)&
done
wait
