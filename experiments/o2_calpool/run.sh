set -eu
py=/data2/yb/reproduction_envs/s0/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
src=../O2_KDHigh_20261213/iemocap
cp "$src/kd.py" .
cp -rL "$src/code" .
ln -s "$src/base" .
sha256sum *.py *.sh *.pt code/dialogue_mixer/*.py ../O2_LOMOSix_20261216/prepare.py >hashes
$py -m pip freeze >environment.txt
export PYTHONPATH=$PWD/code
gpu=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
test "$gpu" = GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4
export CUDA_VISIBLE_DEVICES="$gpu"
for s in 0 1 42; do
 $py -u -c "import kd; kd.ALPHA=1.; kd.run('train','iemocap',$s)" >"$s.log" 2>&1 &
done
wait
for s in 0 1 42;do
 $py -c "import kd; kd.ALPHA=1.; kd.run('verify','iemocap',$s)"
done
