set -eu
source ../O2_ThreeViews_20261215/env.sh
sha256sum *.py *.sh ../O2_ThreeViews_20261215/{three,run_gain}.py ../O2_ThreeViews_20261215/experiments/{o2_m3ed/run,o2_architecture/model}.py ../O2_KDHigh_20261213/{iemocap,meld}/kd.py >hashes
$py -m pip freeze >environment.txt
$py lanes.py >queue.log 2>&1
