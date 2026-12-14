"""Aggregate paired seed results. Run in directory containing the four CSV files."""
import csv
from pathlib import Path
from statistics import mean,stdev

out = []
for ds in ('iemocap','meld','f1','f4'):
    with Path(ds+'.csv').open() as f:
        data = list(csv.DictReader(f))
    lookup = {(r['split'],int(r['pct']),r['mode'],int(r['seed'])):r for r in data}
    assert len(data)==len(lookup)==60
    for pct in (20,100):
        for mode in ('B0','B1','B2','B3','B4'):
            test,train = [[lookup[split,pct,mode,s] for s in (0,1,42)] for split in ('test','train')]
            assert all(t['checkpoint']==r['checkpoint'] for t,r in zip(test,train))
            wf = [float(r['tav']) for r in test]
            if mode=='B0':
                baseline = wf
            diffs = [x-y for x,y in zip(wf,baseline)]
            row = dict(dataset=ds,pct=pct,mode=mode,seed0=wf[0],seed1=wf[1],seed42=wf[2],
                       wf1=mean(wf),sd=stdev(wf),delta=mean(diffs),wins=sum(d>0 for d in diffs))
            for k in ('a','drop_a','margin_a','margin_t','margin_v'):
                for split,records in [('train',train),('test',test)]:
                    row[split+'_'+k] = mean(float(r[k]) for r in records)
            row['audio_gap'] = row['train_a']-row['test_a']
            out.append({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})
with open('summary.csv','w') as f:
    w = csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(out)
