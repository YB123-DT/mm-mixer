#!/bin/bash
# Render a standalone copy in a new IEMOCAP run directory.
set -eu
mkdir iemocap_scripts
for f in count_teacher.py count_teacher.sh count_cache.py count_launch.sh count_report.py; do
    sed -e 's/meld/iemocap/g' -e 's/==50$/==100/' -e 's/kdcount13/kdcounti13/g' "$f" >"iemocap_scripts/$f"
done
cp kd.py iemocap_scripts/
