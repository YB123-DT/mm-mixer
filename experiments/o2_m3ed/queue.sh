#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
P=/data2/yb/reproduction_envs/s0/bin/python
files=(/data2/yb/datasets/M3ED/official/Asent_wav2vec_zh2chmed2e5last-*cls_robert*.pkl)
[[ ${#files[@]} == 1 ]]
while tmux has-session -t '=m3ed_o2_1' 2>/dev/null || tmux has-session -t '=m3ed_o2_2' 2>/dev/null || tmux has-session -t '=m3ed_o2_3' 2>/dev/null || tmux has-session -t '=m3ed_o2_4' 2>/dev/null; do sleep 20; done
for i in 1 2 3 4; do test -f "f$i.done"; done
$P -m experiments.o2_m3ed.summary --o2-only
sha256sum -c native.sha
run() {
    local name=$1 seed=$2 gpu=$3 uuid free util need=$4 out=${1}_${2}
    [[ $gpu =~ ^[0123]$ ]]
    test ! -e "$out"
    while true; do
        read -r uuid free util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
        if ((free>=need)); then break; fi
        sleep 30
    done
    echo "$(date -u) $out $gpu $uuid $free $util"
    CUDA_VISIBLE_DEVICES=$uuid "$P" -u -m experiments.o2_m3ed.baseline "$name" "$seed" "${files[0]}" "$out" > "$out.log" 2>&1
    test -s "$out/metrics.json"
    echo "$(date -u) completed $out"
}
run css 0 2 6500 & p1=$!
run css 1 3 6500 & p2=$!
run sdt 0 0 4200 & p3=$!
run cdcp 0 1 7000 & p4=$!
sleep 55
run css 42 2 6500 & p5=$!
run cdcp 1 3 7000 & p6=$!
run sdt 1 0 4200 & p7=$!
failed=0
wait "$p4" || failed=1
run cdcp 42 1 7000 & p8=$!
wait "$p3" || failed=1
run sdt 42 0 4200 & p9=$!
for pid in "$p1" "$p2" "$p5" "$p6" "$p7" "$p8" "$p9"; do wait "$pid" || failed=1; done
((failed==0)) || exit 1
$P -m experiments.o2_m3ed.summary
