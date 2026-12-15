#!/usr/bin/env bash
set -euo pipefail
. ./env.sh
test ! -e prep_done
: "${SUPPORT_GPUS:?set host GPU indices}"
printf 'SUPPORT_GPUS=%s bash run.sh %s\n' "$SUPPORT_GPUS" "$*" >command.txt
"$py" -m pip freeze >environment.txt
sha256sum *.py *.sh >hashes
ln -s ../O2_M3E_20261214/{experiments,f4.pt} .
"$py" -m unittest -q test_proxy
"$py" proxy.py "$@"
(cd "iemocap_${1}_0" && PYTHONPATH=code "$py" ../conditional.py iemocap "$1" 0 check)
batch=support
if [[ -d "meld_${1}_0" ]]; then
    (cd "meld_${1}_0" && PYTHONPATH=code "$py" ../conditional.py meld "$1" 0 check)
    batch=support-three
fi
"$py" launch.py "$batch" "$@" >queue.log 2>&1
"$py" competition_report.py >scores.txt
PYTHONPATH=iemocap_${1}_0/code:../O2_M3E_20261214 "$py" shuffle_report.py support "$@" >audit.log
