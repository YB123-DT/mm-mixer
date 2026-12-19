from pathlib import Path
import csv
from statistics import mean
root=Path(__file__).parent
def load(name):
    with (root/name).open() as f:
        return {(r['dataset'],r['seed']):{k:float(v) for k,v in r.items() if k not in ('dataset','seed')} for r in csv.DictReader(f)}
old,new=load('scores.csv'),load('strength.csv')
assert old.keys()==new.keys() and len(new)==6
for k,r in new.items():
    assert all(abs(r[m]-old[k][m])<1e-5 for m in ('ZZ','ZD','DZ','DD'))
    assert (r['freeH']-r['freeC'])*r['numerator']>=0
    assert all(0<=r[m]<=1 for m in ('shared','current','past'))
for ds in ('iemocap','meld'):
    rows=[new[ds,str(s)] for s in (0,1,42)]
    for k in ('freeC','freeH','shared','current','past','ZZ','tied','split','swap','nZZ','ntied','nsplit'):
        print(ds,k,*[round(r[k],5) for r in rows],round(mean(r[k] for r in rows),5))
    for k in ('tied','ZZ','swap'):
        print('split minus',k,[round(r['split']-r[k],5) for r in rows])
