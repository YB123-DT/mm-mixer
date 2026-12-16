"""Run on biggpu from CDCP/runs/triples_20261216. Return aggregate results only."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

def read(path):
    return json.loads(path.read_text())

out = {}
for ds, n, epochs in [('iemocap',1623,60), ('meld',2610,30)]:
    runs = []
    old = read(Path('../causal_20261211')/ds.upper()/'manifest.json')
    for seed in (0,1,42):
        d = Path(f'seed{seed}/runs/causal') / ds.upper()
        state = read(d/'state.json')
        assert state['status'] == 'completed' and state['phase'] == 'verified', d
        m = read(d/'manifest.json')
        assert m['causal_context'] and m['config'] == dict(old['config'],seed=seed)
        assert m['feature']['sha256'] == old['feature']['sha256']
        assert m['fixed_defaults'] == old['fixed_defaults']
        for f in ('train.py','model.py','MOE.py','dataloader.py','eval.py'):
            assert m['source_sha256'][f] == old['source_sha256'][f]
        hist = read(d/'history.json')
        assert len(hist) == epochs
        r = read(d/'official_best_evaluation.json')
        assert r['epoch'] == np.argmax([i['test_fscore'] for i in hist])+1
        with np.load(d/'official_best_evaluation.npz') as a:
            y,p = a['labels'].reshape(-1),a['preds'].reshape(-1)
        assert len(y)==len(p)==n
        acc = 100 * np.mean(y==p)
        wf1 = 100 * f1_score(y,p,average='weighted')
        assert abs(acc-r['accuracy'])<.0051 and abs(wf1-r['weighted_f1'])<.0051
        runs.append(dict(seed=seed,epoch=r['epoch'],acc=acc,wf1=wf1,
                         class_f1=(100*f1_score(y,p,average=None)).tolist(),gpu=state['gpu_uuid'],
                         run=str(d),feature_sha256=m['feature']['sha256'],code=m['source_sha256'],
                         config=m['config'],command=m['train_command'],pid=state['pid'],
                         final_wf1=state['weighted_f1']))
    out[ds]=runs
print(json.dumps(out,indent=2))
