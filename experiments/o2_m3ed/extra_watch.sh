#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
remote=/data2/yb/multimodalERC/M3ED_extra_1216
out=results/o2_m3ed/extra
mkdir -p "$out"
while :; do
    if report=$(ssh -o ConnectTimeout=10 biggpu "cd $remote; for log in ada2i.*.fast.log dialoguernn.*.log; do echo \"\$log \$(tail -1 \$log)\"; done; find runs/dialoguernn_* fast/ada2i_* -name metrics.json 2>/dev/null|wc -l"); then
        echo "$(date -u) $report"
        if grep -Eq 'Error:|out of memory|Killed' <<<"$report"; then exit 1; fi
        if [[ $(tail -1 <<<"$report") == 6 ]]; then break; fi
    fi
    sleep 180
done
ssh biggpu "cd $remote; source env.sh; sha256sum -c manifest.sha256 fast.sha256 && \$PY extra_collect.py"
scp -q "biggpu:$remote/extra_summary.json" "$out/"
for model in ada2i dialoguernn; do
    src=runs
    if [[ $model == ada2i ]]; then src=fast; fi
    for seed in 0 1 42; do
        scp -q "biggpu:$remote/$src/${model}_${seed}/metrics.json" "$out/${model}_${seed}.json"
    done
    scp -q "biggpu:$remote/$src/${model}_0/config.json" "$out/${model}_config_seed0.json"
done
