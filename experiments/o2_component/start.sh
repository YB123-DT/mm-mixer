set -eu
source ../O2_ThreeViews_20261215/env.sh
unset PYTHONPATH
cp ../MM_Mixer_DialogueCSS_BlockOrder_20261211/source_commit.txt .
cp ../MM_Mixer_O2Axes_20261212/run.py .
sha256sum *.py plan.json > manifest
$py -m pip freeze > environment.txt
$py prepare.py
$py check.py
$py launch.py
