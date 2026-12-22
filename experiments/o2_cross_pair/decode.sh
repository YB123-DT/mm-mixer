set -eu
export USE_TF=0 OMP_NUM_THREADS=2
for k in "$@"; do
  cd "$k"
  cp ../../PairQwen1222/*.json .
  cp ../{names,decode}.py .
  sha256sum *.json *.py > manifest
  ~/anaconda3/envs/emotion_qwen/bin/python -u decode.py "$k" >log 2>&1
  echo 0 >status
  cd ..
done
