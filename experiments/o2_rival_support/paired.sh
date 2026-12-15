#!/usr/bin/env bash
# Run in an empty audit directory next to the completed student sweeps.
set -euo pipefail
. ./env.sh
modes=(identity amount votes human unaligned classonly randomize equal panel panelfull panelmix panelid panelcross)
sweeps=(SupportFull Panel)
if [[ "${2:-}" == counts ]]; then
    modes=(identity human joint reverse reassign unanimous)
    sweeps=(SupportFull Coannotation)
elif [[ "${2:-}" == clear ]]; then
    modes=(identity human unanimous clearonly clearmean clearrandom skill skillshare skillshuffle)
    sweeps=(SupportFull Coannotation Clear)
fi
for mode in "${modes[@]}"; do
    for ds in iemocap f4; do
        for seed in 0 1 42; do
            key=${ds}_${mode}_${seed}
            sources=()
            for d in "${sweeps[@]}"; do
                parent=../O2_${d}_20261215
                if test -d "$parent/$key"; then sources+=("$parent/$key"); fi
            done
            test "${#sources[@]}" -eq 1
            source_dir=${sources[0]}
            test -f "$source_dir/verified"
            if ! test -L "$key"; then ln -s "$source_dir" "$key"; fi
            test "$key" -ef "$source_dir"
        done
    done
done
export PYTHONPATH=iemocap_identity_0/code:../O2_M3E_20261214
if [[ "$1" == cpu ]]; then
    "$py" shuffle_report.py support "${modes[@]}"
else
    case "$1" in 0|1|2|3|5|6|7) ;; *) exit 1;; esac
    read -r uuid free util < <(nvidia-smi -i "$1" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    echo "GPU $1 $uuid $free $util"
    test "$free" -ge 5500 && test "$util" -lt 90 || exit 2
    export CUDA_VISIBLE_DEVICES="$uuid"
    "$py" correction.py replay mean "${modes[@]}"
fi
