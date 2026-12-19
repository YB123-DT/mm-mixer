import csv
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
with (root.parents[2]/'results/o2_axes/interventions.csv').open() as f:
    ref={(r['dataset'],r['seed'],r['mode']):float(r['WF1']) for r in csv.DictReader(f) if r['split']=='test'}
with (root/'scores.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==6
for ds in ['iemocap','meld']:
    subset=[r for r in rows if r['dataset']==ds]
    assert [r['seed'] for r in subset]==['0','1','42']
    for r in subset:
        for m,old in [('ZZ','O2'),('HH','12_ZZH')]:
            assert abs(float(r[m])-ref[ds,r['seed'],old])<1e-5
    print(ds)
    for b in ['H','D']:
        vals=[]
        for r in subset:
            a,c,h,z=[float(r[m]) for m in [b+b,'Z'+b,b+'Z','ZZ']]
            vals.append([a,c,h,z,((c-a)+(z-h))/2,((h-a)+(z-c))/2,z-h-c+a])
        for name,v in zip(['base','current','past','both','current effect','past effect','interaction'],zip(*vals)):
            print(b,name,round(mean(v),4),[round(x,3) for x in v])
