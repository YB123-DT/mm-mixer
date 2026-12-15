#!/usr/bin/env bash
# Refit vote teachers only where 52 unmatched examples used to need teacher fallback.
set -euo pipefail
. ./env.sh
"$py" -m pip freeze > environment.txt
sha256sum *.py *.sh > hashes
ln -s ../O2_M3E_20261214/experiments .
"$py" full.py direct
(cd iemocap_direct_0 && PYTHONPATH=code "$py" ../conditional.py iemocap direct 0 check)
"$py" launch.py support-iemocap direct >queue.log 2>&1
"$py" - <<'PY'
from conditional_report import collect
for seed in (0, 1, 42):
    print(seed, collect('iemocap','direct',seed))
PY
