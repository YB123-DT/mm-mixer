set -eu
source env.sh
for ds in iemocap f4 f1 meld; do
    while [ "$(find . -maxdepth 2 -path "./${ds}_??_ce?/verified" |wc -l)" -lt 4 ]; do sleep 5; done
    if [ ! -f "${ds}_mass.json" ]; then "$py" prepare.py "$ds"; fi
done
touch ready
