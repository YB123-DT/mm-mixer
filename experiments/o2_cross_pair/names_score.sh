set -eu
cd "$(dirname "$0")/../.."
for m in "$@";do
  label=Qwen2.5-7B-Instruct
  if [[ $m == llama ]];then label=Llama-3.2-1B-Instruct;fi
  if [[ $m == yi ]];then label=Yi-1.5-6B-Chat;fi
  sed "s|mm_qwen1222|mm_names1222/$m|g;s/Qwen2.5-7B-Instruct/$label/g;s/qwen.csv/${m}_names.csv/g" experiments/o2_cross_pair/qscore.py | OPENBLAS_NUM_THREADS=1 python -c 'import sys;__file__="experiments/o2_cross_pair/qscore.py";exec(sys.stdin.read())' iemocap f4
done
