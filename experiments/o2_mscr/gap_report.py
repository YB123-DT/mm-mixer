import csv
import json
import statistics
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


rows=[]
trace=[]
split=None
for group in ('CE','Syn','M4','Gap'):
    scores=[]
    for seed in (0,1,42):
        p=Path(f'{group}_{seed}')
        if not (p/'verified.json').exists():
            continue
        meta=read(p/'job.json')
        assert meta['group']==group and meta['seed']==seed
        ids=meta['fit'],meta['held']
        if split is None:
            split=ids
        assert ids==split and not set(ids[0]) & set(ids[1])
        root=p/f'runs/iemocap_O2_seed{seed}'
        cfg=read(root/'config.json')
        assert cfg['train_dialogue_ids']==ids[0]
        assert not (set(ids[0])|set(ids[1])) & set(cfg['test_dialogue_ids'])
        v=read(p/'verified.json')
        curve=[100*r['weighted_f1'] for r in read(root/'history.json')]
        assert len(curve)==100 and max(curve)==v['peak'] and v['epoch']==curve.index(max(curve))+1
        with open(p/'gap.csv') as f:
            log=list(csv.DictReader(f))
        assert len(log)==100
        if group!='CE':
            with open(p/'sensitivity.csv') as f:
                sens=list(csv.DictReader(f))
            assert len(sens)==100
        flags=[0]*3
        counts=[0]*3
        before=[0]*3
        for i,r in enumerate(log,1):
            assert int(r['epoch'])==i
            if group=='Gap':
                if not any(flags):
                    assert float(sens[i-1]['dom'])==0
                counts=[x+y for x,y in zip(counts,flags)]
                if i==v['epoch']:
                    before=counts[:]
            if group=='Syn':
                assert float(sens[i-1]['dom'])==0
            trace.append(dict(group=group,seed=seed,**r))
            flags=[int(float(r['gap_'+m])>1.645*float(r['se_'+m])) for m in 'tav']
            assert flags==[int(r['next_'+m]) for m in 'tav']
        rows.append([group,seed,v['epoch'],v['peak']]+(counts+before if group=='Gap' else ['']*6))
        scores.append(v['peak'])
    if len(scores)==3:
        print(group,scores,statistics.mean(scores),statistics.stdev(scores))
print('verified',len(rows))
if len(rows)==12:
    with open('scores.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('group seed epoch peak t a v t_to_peak a_to_peak v_to_peak'.split())
        w.writerows(rows)
    with open('gap_trace.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(trace[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(trace)
    Path('split.json').write_text(json.dumps(dict(fit=split[0],held=split[1]),indent=2)+'\n')
