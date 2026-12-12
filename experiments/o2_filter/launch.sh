set -eu
mkdir logs runs
for seed in 0 1 42; do
 for mode in static dynamic; do
  for ds in meld iemocap; do
    gpu=0
    if [ "$ds" = meld ]; then gpu=2; fi
    if [ "$mode" = dynamic ]; then gpu=$((gpu+1)); fi
    read -r uuid free < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ',')
    [ "$free" -gt 8000 ]
    key=${mode}-${ds}_O2_seed${seed}
    CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python -u run.py "$key" >logs/"$key".log 2>&1 &
    echo "$key $! $gpu $uuid $free" >>jobs.txt
    sleep 1
  done
 done
done
wait
