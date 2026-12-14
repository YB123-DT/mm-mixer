#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
for ds in iemocap meld; do
    for m in pool mass partial; do
        mkdir -p ${ds}_$m/runs
        (cd ${ds}_$m; for f in base code source_commit.txt; do ln -s ../../O2_KDHigh_20261213/$ds/$f .; done)
    done
    (cd ${ds}_pool; PYTHONPATH=$PWD/code "$py" ../rival.py "$ds" pool 0 prepare)
    for m in pool mass partial; do
        (cd ${ds}_$m; PYTHONPATH=$PWD/code "$py" ../rival.py "$ds" "$m" 0 check && touch ready) &
    done
    wait
    for m in pool mass partial; do test -f ${ds}_$m/ready; done
done
