"""Run in each O2_KDHigh_20261213 dataset directory with archived code on PYTHONPATH."""
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import f1_score
import torch
from kd import read, digest, setup, loader, reload_model, SEEDS

ds = sys.argv[1]
meta = read(Path('T1_A1') / (ds+'.json'))
assert meta['temperature'] == meta['alpha'] == 1
cfg = setup(ds, 0)
batches = list(loader(cfg, 'test'))
y = torch.cat([b['labels'][b['umask']] for b in batches]).numpy()

def wf(pred):
    return 100*f1_score(y, pred, average='weighted')

@torch.no_grad()
def replay(root):
    probs = []
    for seed in SEEDS:
        d = Path(root) / f'{ds}_O2_seed{seed}'
        path = d/'best_test.pt'
        if root == 'base':
            assert digest(path) == meta['teachers'][str(seed)]
        m = reload_model(cfg, path)
        p = torch.cat([m(b)['logits'][b['umask']].softmax(-1) for b in batches]).numpy()
        ref = read(d/'best_test_predictions.json')
        assert np.array_equal(y, ref['labels']) and np.array_equal(p.argmax(1), ref['predictions'])
        assert abs(wf(p.argmax(1))/100-max(r['weighted_f1'] for r in read(d/'history.json')))<1e-8
        probs.append(p)
    return np.stack(probs)

p, q = replay('base'), replay('T1_A1/runs')
t, s = p.argmax(-1), q.argmax(-1)
ens = p.mean(0).argmax(-1)
votes = (t==y).sum(0)
print(ds,'teacher',list(map(wf,t)),'ensemble',wf(ens),'student',list(map(wf,s)))
print('votes,n,ensemble_correct,student_correct_across_seeds,net_vs_teacher,net_vs_ensemble')
for i in range(4):
    mask = votes==i
    a = int((ens[mask]==y[mask]).sum())
    b = int((s[:,mask]==y[mask]).sum())
    print(i,mask.sum(),a,b,b-i*mask.sum(),b-3*a,sep=',')
print('student vs ensemble fixed/broken',[(int(((z==y)&(ens!=y)).sum()),int(((z!=y)&(ens==y)).sum())) for z in s])
print('seed pair disagreement CE/KD',*[np.mean([np.mean(r[i]!=r[j]) for i,j in [(0,1),(0,2),(1,2)]]) for r in (t,s)])
