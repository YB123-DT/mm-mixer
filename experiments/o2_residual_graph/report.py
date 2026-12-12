from pathlib import Path
from statistics import mean,stdev
import json,csv

root=Path('results/o2_residual_graph')
def read(p):
    return json.loads(p.read_text())
rows=[]
for name in ('O2','loo','graph','first'):
    group=[]
    for seed in (0,1,42):
        key=f'iemocap_O2_seed{seed}'
        ref=root.parent/'dialogue_css_block_order_20261211/runs'/key
        folder=ref if name=='O2' else root/'runs'/(name+'-'+key)
        a,b=read(ref/'config.json'),read(folder/'config.json')
        for k in ('model','train_dialogue_ids','test_dialogue_ids','parameter_count','pickle_sha256'):
            assert a[k]==b[k]
        for k,v in a['training'].items():
            if k!='output':
                assert b['training'][k]==v
        hist=read(folder/'history.json')
        assert [x['epoch'] for x in hist]==list(range(1,101))
        v=[100*x['weighted_f1'] for x in hist]
        best=read(folder/'best_test_metrics.json')
        assert max(v)==best['weighted_f1']*100
        row=dict(mode=name,seed=seed,peak=max(v),epoch=best['epoch'],acc=100*best['accuracy'],
                 macro=100*best['macro_f1'],final=v[-1],last10=mean(v[-10:]))
        if name!='O2':
            assert read(folder/'verify.json')['reloaded']
            exp=read(folder/'intervention.json')
            assert exp['none']['wf1']==max(v)
            for i in ('1','2','12'):
                row['restore'+i]=exp[i]['wf1']-max(v)
        rows.append(row)
        group.append(row)
    print(name)
    for k in group[0]:
        if k not in ('mode','seed'):
            vs=[r[k] for r in group]
            print(k,*(round(x,3) for x in vs),round(mean(vs),4),round(stdev(vs),3))
with (root/'scores.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[-1]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
