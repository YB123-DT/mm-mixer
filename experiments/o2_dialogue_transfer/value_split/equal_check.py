import csv
from pathlib import Path
from statistics import mean

def load(name):
    with Path(__file__).with_name(name).open() as f:
        return {(r['dataset'],r['seed']):{k:float(v) for k,v in r.items() if k not in ('dataset','seed')} for r in csv.DictReader(f)}
old=load('scores.csv')
new=load('equal.csv')
assert len(new)==6 and new.keys()==old.keys()
for k,row in new.items():
    assert all(abs(row[m]-old[k][m])<1e-6 for m in ('DD','ZD','DZ','ZZ'))
for ds in ('iemocap','meld'):
    rows=[new[ds,str(s)] for s in (0,1,42)]
    for a,b in [('DZ','ZD'),('past','cur'),('nllpast','nllcur'),('past','DD'),('cur','DD'),('normP','normC'),('budget','active')]:
        print(ds,a,b,round(mean(r[a] for r in rows),5),round(mean(r[b] for r in rows),5),[round(r[a]-r[b],5) for r in rows])
