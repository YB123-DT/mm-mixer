"""Compare single-block cuts with the existing two-block T to A intervention."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import f1_score

root = Path('results/o2_scale_20261212')
new, old = [json.loads((root/f).read_text()) for f in ('ta_layers.json','edges.json')]
assert new['source']==old['source']
rows = []
for a,b in zip(new['runs'],old['runs']):
    assert all(a[k]==b[k] for k in ('seed','checkpoint','config','data','lengths','wf1'))
    ref = Path(f"results/dialogue_css_block_order_20261211/runs/iemocap_O2_seed{a['seed']}")
    saved = json.loads((ref/'best_test_predictions.json').read_text())
    y,p = map(np.array,(saved['labels'],saved['predictions']))
    assert len(y)==1623 and np.isclose(f1_score(y,p,average='weighted'),a['wf1'])
    sets = []
    for cut in [a['cuts']['T->A_B1'],a['cuts']['T->A_B2'],b['cuts']['T->A']]:
        assert cut['weights']==b['cuts']['T->A']['weights']
        q=p.copy()
        i,j=np.array(cut['changes']).T
        q[i]=j
        assert abs(f1_score(y,q,average='weighted')-cut['wf1'])<1e-10
        fix=(p!=y)&(q==y)
        harm=(p==y)&(q!=y)
        sets.append((fix,harm))
        rows.append([a['seed'],100*cut['wf1'],100*(cut['wf1']-a['wf1']),fix.sum(),harm.sum()])
    print(a['seed'],cut['weights'],'overlap',np.logical_and(*sets[0:2]).sum(1),
          'B1 & both',np.logical_and(sets[0],sets[2]).sum(1))
arr=np.array(rows).reshape(3,3,5)
assert list(arr[:,0,0])==[0,1,42]
print(arr,arr[:,:,1:3].mean(0),arr[:,:,3:].sum(0))
