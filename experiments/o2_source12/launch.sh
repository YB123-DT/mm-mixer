set -eu
mkdir logs runs
for seed in 0 1 42; do
  for ds in iemocap meld; do
    gpu=2
    if [ "$ds" = meld ]; then gpu=3; fi
    read -r uuid free < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ',')
    [ "$free" -gt 8000 ]
    key=${ds}_O2_seed${seed}
    CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python -u run.py "$key" >logs/"$key".log 2>&1 &
    echo "$key $! $gpu $uuid $free" >>jobs.txt
    sleep 1
  done
done
wait
