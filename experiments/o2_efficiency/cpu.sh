#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$PWD" CUDA_VISIBLE_DEVICES=-1
script="$(dirname "$(realpath "$0")")/cpu.py"
for model in mixer cdcp magtkd css sdt ada2i mmgcn mmdfn m3net confilmer dialoguernn; do
 for mode in count cpu; do
  file="${model}_$mode"
  if [ ! -s "$file.json" ];then
   taskset -c "${CORE:-33}" /data2/yb/reproduction_envs/s0/bin/python "$script" "$model" "$mode" >"$file.log" 2>&1
  fi
 done
done
