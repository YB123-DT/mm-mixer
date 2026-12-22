set -eu
export OMP_NUM_THREADS=2 USE_TF=0
for pair in 42:2 1:7 0:2;do
 seed=${pair%:*}; gpu=${pair#*:}
 uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
 case "$uuid" in GPU-a8bb25f8-*|GPU-c38d9fe1-*) ;; *) exit 1;; esac
 if [[ $seed == 0 ]]; then while [[ ! -s 42/status ]]; do sleep 5; done; sleep 3; fi
 test "$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 22000
 mkdir "$seed"; cd "$seed"
 cp ../../PairRetrieve1222/iemocap/{decode.py,names.py,iemocap.json,retrieved.npz} .
 cp ../null_history.py .
 sha256sum *.py *.json *.npz >manifest
 export CUDA_VISIBLE_DEVICES="$uuid"
 nohup bash -c '~/anaconda3/envs/emotion_qwen/bin/python -u null_history.py "$1"; echo $? >status' _ "$seed" >log 2>&1 </dev/null &
 echo "$seed $uuid $!" |tee -a ../jobs
 cd ..
done
