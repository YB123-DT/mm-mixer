import csv
import json
from pathlib import Path

with open('scores.csv','w') as f:
    out = csv.writer(f)
    out.writerow(['mode','seed','selection','epoch','wf1','accuracy'])
    for mode,root in [('mean',Path('../O2_KDHigh_20261213/iemocap/T1_A1')),('motion',Path('.'))]:
        for seed in (0,1,42):
            d = root / f'runs/iemocap_O2_seed{seed}'
            metrics = json.loads((d/'best_test_metrics.json').read_text())
            history = json.loads((d/'history.json').read_text())
            assert len(history)==100 and metrics['weighted_f1']==max(r['weighted_f1'] for r in history)
            out.writerow([mode,seed,metrics['selection'],metrics['epoch'],100*metrics['weighted_f1'],100*metrics['accuracy']])
