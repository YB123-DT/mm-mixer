set -eu
grep -qx verified prep.log
sha256sum prepare.py launch.sh run.py train.sh env.sh > manifest
for mode in shuffle single cross random; do
  case "$mode" in shuffle|cross) gpu=3;; *) gpu=6;; esac
  d=../O2_Match1219_$mode
  cp run.py prep.log "$d/"
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12000
  sed "s/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=$uuid/" env.sh > "$d/env.sh"
  sed "s/-i 2 /-i $gpu /g" train.sh > "$d/train.sh"
  (cd "$d"; bash train.sh >queue 2>&1 && touch complete) &
  echo "$mode $gpu $uuid $!"
done
wait
