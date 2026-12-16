set -eu
source ../O2_ThreeViews_20261215/env.sh
sed "s/('full','mass')/('brier','equal')/" ../O2_LOMOStudents_20261216/student.py > student.py
sed -e "s/('full','mass')/('brier','equal') if (ds,mode)!=('meldB','equal')/" ../O2_LOMOStudents_20261216/lanes.py > lanes.py
sha256sum *.py *.sh ../O2_ThreeViews_20261215/{three,run_gain}.py ../O2_ThreeViews_20261215/experiments/{o2_m3ed/run,o2_architecture/model}.py ../O2_KDHigh_20261213/{iemocap,meld}/kd.py ../O2_LOMOStudents_20261216/weights.json >hashes
"$py" -m pip freeze >environment.txt
"$py" lanes.py student
