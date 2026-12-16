#!/usr/bin/env bash
set -eu
cp ../O2_ThreeViews_20261215/env.sh .
bash start.sh >grid.log 2>&1
source env.sh
"$py" evaluate.py >test.log
