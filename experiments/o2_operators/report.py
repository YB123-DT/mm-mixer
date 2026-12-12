from pathlib import Path
from statistics import mean,stdev
import json,csv

root=Path('results/o2_operators')
def read(p):
    return json.loads(p.read_text())
rows=[]
for name in ('O2','rotation','kron','angle10'):
    group=[]
    for seed in (0,1,42):
        key=f'iemocap_O2_seed{seed}'
        ref=root.parent/'dialogue_css_block_order_20261211/runs'/key
        folder=ref if name=='O2' else root/'runs'/(name+'-'+key)
        if name=='angle10':
            folder=root/'angle10/runs'/('rotation-'+key)
        a,b=read(ref/'config.json'),read(folder/'config.json')
        for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert a[k]==b[k]
        for k,v in a['training'].items():
            if k!='output':
                assert b['training'][k]==v
        hist=read(folder/'history.json')
        if name=='angle10':
            assert all(abs(x['learning_rates'][1]-10*x['learning_rate'])<1e-12 for x in hist)
        assert [x['epoch'] for x in hist]==list(range(1,101))
        v=[100*x['weighted_f1'] for x in hist]
        best=read(folder/'best_test_metrics.json')
        assert max(v)==best['weighted_f1']*100
        row=dict(mode=name,seed=seed,peak=max(v),epoch=best['epoch'],acc=100*best['accuracy'],
                 macro=100*best['macro_f1'],final=v[-1],last10=mean(v[-10:]))
        if name!='O2':
            assert read(folder/'verify.json')['reloaded']
            assert b['parameter_count']==a['parameter_count']+dict(rotation=1536,kron=8204,angle10=1536)[name]
            impact=read(folder/'impact.json')
            assert impact['steps']==[4*row['epoch']]
            row.update(layer1_pct=impact['ratio_pct'][0],layer2_pct=impact['ratio_pct'][1],flips=impact['flipped_vs_O2'])
            base_scores=[100*x['weighted_f1'] for x in read(ref/'history.json')]
            row['mae100']=mean(abs(x-y) for x,y in zip(v,base_scores))
            row['same100']=sum(x==y for x,y in zip(v,base_scores))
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
