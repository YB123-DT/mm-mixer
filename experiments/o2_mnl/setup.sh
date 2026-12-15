set -eu
cp -r ../O2_Phase_20261215/{zkd.py,env.sh,experiments} .
sed -i -e 's/epoch_hook=None):/epoch_hook=None, regularizer=None):/' \
 -e '/^    opt = torch.optim.AdamW/i\    if regularizer is not None: regularizer.attach(net)' \
 -e '/^            assert torch.isfinite(loss)/i\            if regularizer is not None: loss = loss + regularizer(b["y"],mask)' experiments/o2_m3ed/run.py
sha256sum mnl.py lane.sh env.sh zkd.py experiments/*/*.py ../O2_KDHigh_20261213/{iemocap,meld}/kd.py >snapshot.sha
