set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data2/yb/reproduction_envs/s0/bin/python
python3 prepare.py
cp ../O2_KDHigh_20261213/iemocap/kd.py kd.py
sed -i 's/assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())/check(model)/' kd.py
grep 'check(model)' kd.py
"$py" -m pip freeze >environment.txt
sha256sum *.py *.sh code/dialogue_mixer/model.py >manifest
