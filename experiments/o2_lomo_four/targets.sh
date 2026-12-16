set -eu
source ../O2_ThreeViews_20261215/env.sh
for ds in iemocap f4 f1 meld; do
    "$py" prepare.py "$ds"
done
touch ready
