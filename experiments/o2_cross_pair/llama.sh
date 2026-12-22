#!/bin/bash
set -eu
# Prepare in this directory, copy generated files to the private inference directory.
if [[ $1 == prepare ]]; then
  sed "s|/data2/yb/models/Qwen2.5-7B-Instruct|./model|;s/tokenize=True)/tokenize=True,date_string='22 Dec 2026')/" qinfer.py > ../../../mm_llama1222/qinfer.py
  sed -i "/^tok=AutoTokenizer/a tok.pad_token=tok.eos_token" ../../../mm_llama1222/qinfer.py
  sed 's|/data2/yb/models/Qwen2.5-7B-Instruct/config.json|model/*|' launch.sh > ../../../mm_llama1222/launch.sh
else
  cd ../..
  sed 's/mm_qwen1222/mm_llama1222/g;s/Qwen2.5-7B-Instruct/Llama-3.2-1B-Instruct/g;s/qwen.csv/llama.csv/g' experiments/o2_cross_pair/qscore.py | OPENBLAS_NUM_THREADS=1 python -c 'import sys;__file__="experiments/o2_cross_pair/qscore.py";exec(sys.stdin.read())' "${@:2}"
fi
