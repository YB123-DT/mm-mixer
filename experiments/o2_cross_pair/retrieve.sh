set -eu
export OMP_NUM_THREADS=2 USE_TF=0
for ds in iemocap f4;do
  export CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4
  if [[ $ds == f4 ]];then export CUDA_VISIBLE_DEVICES=GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e;fi
  test $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 22000
  mkdir "$ds"; cd "$ds"
  cp ../../PairDecode1222/label/{names.py,decode.py,$ds.json,$ds.npz} .
  cp ../retrieve.py .
  sha256sum *.py *.json *.npz >manifest
  nohup bash -c "~/anaconda3/envs/emotion_qwen/bin/python -u retrieve.py $ds; echo \$? >status" >log 2>&1 </dev/null &
  echo "$ds $!"
  cd ..
done
