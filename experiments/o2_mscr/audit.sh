set -eu
# Run from the frozen O2_MSCR_Gates_20261215 directory on a healthy GPU.
. ./env.sh
export PYTHONPATH="$PWD:$PWD/.."
seed=$1
card=$2
[[ "$card" =~ ^[0123567]$ ]]
read -r uuid free < <(nvidia-smi -i "$card" --query-gpu=uuid,memory.free --format=csv,noheader,nounits|tr -d ',')
[[ "$uuid" == GPU-* && "$free" -gt 5500 ]]
sha256sum -c --quiet snapshot.sha
mkdir "audit_$seed"
cd "audit_$seed"
cp ../gradient_audit.py .
sed -e '/^        h = h \* active/i\        self.audit_input = h = h.requires_grad_()' \
    -e 's/head(h\[:,\:,m\])/head(h[:,:,m].detach())/' \
    -e '/^        reg = gate/i\        self.audit_terms = PARAMS["dom"]*dom.mean(), PARAMS["syn"]*syn.mean()' ../mscr.py > mscr.py
export PYTHONPATH="$PWD:$PYTHONPATH"
CUDA_VISIBLE_DEVICES=$uuid "$py" -u gradient_audit.py "$seed"
