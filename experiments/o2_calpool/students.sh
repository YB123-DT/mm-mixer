set -eu
source ../O2_ThreeViews_20261215/env.sh
ds=$1
gpu=$2
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
case "$uuid" in GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4|GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a|GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62) ;; *) exit 1;; esac
export CUDA_VISIBLE_DEVICES=''
"$py" targets.py "$ds"
export CUDA_VISIBLE_DEVICES=$uuid
if [ "$ds" = meld ];then ds=meldB;fi
for mode in linear prior poe; do
 for seed in 0 1 42; do
   while [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 4000 ];do sleep 10;done
   "$py" -u student.py "$ds" "$mode" "$seed" >"${ds}_${mode}_$seed.log" 2>&1 &
 done
 if [ "$mode" = prior ]; then wait; fi
done
wait
