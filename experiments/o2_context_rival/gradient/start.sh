set -eu
source ../O2_ContextRival_1217/env.sh
export CUDA_VISIBLE_DEVICES=GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e
for ds in iemocap meld f4;do
 for mode in kd proj;do
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,memory.free,utilization.gpu --format=csv
  test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 6000
  "$py" -u run.py "$ds" "$mode" "$1" >"${ds}_${mode}_$1.log" 2>&1 &
  echo $!
 done
done
wait
