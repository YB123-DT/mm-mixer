"""python experiments/o2_scale_20261212/closure.py CACHE (cosine replay in CACHE/cosine)."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import numpy as np

root = Path('results/o2_scale_20261212')
before = (root/'PAIRS.md').read_bytes()
with redirect_stdout(io.StringIO()):
    detail = runpy.run_path(str(Path(__file__).with_name('pairs.py')))['details']
assert (root/'PAIRS.md').read_bytes() == before
records = []
for run in json.loads((root/'cosine_audit.json').read_text())['runs']:
    ds, seed = run['dataset'], run['seed']
    name = Path(run['run']).name+'.npz'
    file = Path(sys.argv[1])/'cosine'/name
    assert hashlib.sha256(file.read_bytes()).hexdigest()==run['export']
    data = np.load(file)
    original = np.load(Path(sys.argv[1])/name)
    assert all(np.array_equal(original[k],data[k]) for k in original.files)
    idx = np.concatenate([t['e'] for t in detail if t['ds']==ds and t['seed']==seed])
    assert len(np.unique(idx))==len(idx)
    y, a, cos = data['y'], data['a'], data['cos']
    p = data['z'].argmax(1)
    assert (p[idx]!=y[idx]).all() and a[idx,:2].all()
    preds = []
    for m in 'TA':
        rows = json.loads(Path(f'results/dialogue_synib_negative_followup_20261211/confidence/{ds}_{m}_seed0.json').read_text())['rows']
        preds.append(np.array([r['prediction'] for r in rows])[idx])
    t,u = preds
    both = (t!=y[idx]) & (u!=y[idx])
    counts = [int(x.sum()) for x in (both,both&(t==u),(t==p[idx])&(u==p[idx]))]
    rec = dict(dataset=ds,seed=seed,n=len(idx),both_wrong=counts[0],same_wrong=counts[1],same_as_o2=counts[2])
    for cohort,ix in [('test',np.arange(len(y))),('matched_errors',idx)]:
        rec[cohort]={}
        for j,(l,r) in enumerate(((0,1),(0,2),(1,2))):
            valid = ix[a[ix,l]&a[ix,r]]
            vals = cos[valid,:,j]
            assert np.isfinite(vals).all() and np.max(abs(vals))<=1.000001
            rec[cohort]['TAV'[l]+'TAV'[r]]=dict(n=len(valid),mean=vals.mean(0).tolist(),
                abs_mean=abs(vals).mean(0).tolist(),p90=np.percentile(vals,90,axis=0).tolist())
    records.append(rec)
    print(ds,seed,len(idx),counts)
for ds in ('iemocap','meld','all'):
    rr = [r for r in records if ds in ('all',r['dataset'])]
    print(ds,[sum(r[k] for r in rr) for k in ['n','both_wrong','same_wrong','same_as_o2']])
    for group in ('test','matched_errors'):
        print(group,np.array([[np.average([r[group][m][k] for r in rr],axis=0,weights=[r[group][m]['n'] for r in rr]) for k in ('mean','abs_mean','p90')] for m in ('TA','TV','AV')]).round(4))
assert sum(r['n'] for r in records)==1163
(root/'closure.json').write_text(json.dumps(records,indent=2)+'\n')
