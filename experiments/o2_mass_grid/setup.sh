set -eu
src=../O2_ViewFactor_20261215
cp "$src"/{css,intervene,m3,specialist,study,transfer,preflight}.py .
cp "$src"/env.sh .
ln -s ../O2_KDViews_20261214/experiments .
ln -s ../O2_ViewTransfer_20261215/f4.pt .
sed "s/^MODES = .*/MODES = ('mass1','mass2','mass3','mass4')/" "$src"/factor.py >factor.py
source env.sh
sha256sum *.py *.sh ../O2_KDHigh_20261213/{iemocap,meld}/kd.py experiments/o2_m3ed/run.py >source.sha256
nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv >devices.csv
$py -m pip freeze >environment.txt
$py grid.py >targets.log
$py lanes.py >queue.log 2>&1
