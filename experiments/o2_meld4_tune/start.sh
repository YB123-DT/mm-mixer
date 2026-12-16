set -eu
source env.sh
sha256sum *.py *.sh ../O2_KDHigh_20261213/meld/kd.py ../O2_ThreeViews_20261215/three.py >hashes
$py -m pip freeze >environment.txt
test -s teachers.json || "$py" data.py
"$py" sweep.py
