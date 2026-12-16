#!/usr/bin/env bash
# Run from a fresh private sibling of O2_ThreeViews_20261215 on biggpu.
set -eu
source ../O2_ThreeViews_20261215/env.sh
cp ../O2_ThreeViews_20261215/env.sh .
sha256sum *.py *.sh ../O2_ThreeViews_20261215/{three,run_gain}.py ../O2_ThreeViews_20261215/experiments/{o2_m3ed/run,o2_architecture/model}.py ../O2_KDHigh_20261213/{iemocap,meld}/kd.py >hashes
"$py" -m pip freeze >environment.txt
"$py" dev_jobs.py >dev.log 2>&1
"$py" prepare.py weights
"$py" lanes.py teacher >teachers.log 2>&1
bash targets.sh >targets.log 2>&1
"$py" audit.py
"$py" lanes.py student >students.log 2>&1
"$py" collect.py
test -s records.json
