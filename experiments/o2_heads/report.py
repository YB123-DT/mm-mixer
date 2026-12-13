import csv
from pathlib import Path
from statistics import mean
root=Path('results/o2_heads')
data=list(csv.DictReader((root/'effects.csv').open()))
assert len(data)==864
def group(name,g):
    r=[x for x in data if x['cut']==name and x['group']==g]
    assert len(r)==12 and all(int(i['err'])-int(i['base_err'])==int(i['broken'])-int(i['fixed']) for i in r)
    return r

def change(name,g,fold=None):
    rs=[x for x in group(name,g) if fold is None or int(x['fold'])==fold]
    return 100*sum(int(x['err'])-int(x['base_err']) for x in rs)/sum(int(x['n']) for x in rs)

rows=[]
for name in sorted(set(x['cut'] for x in data)):
    r=group(name,'all')
    d=[float(x['wf1'])-float(x['base']) for x in r]
    row=dict(mode=name,wf1_delta=mean(d),wins=sum(x>0 for x in d))
    for g in ('shift','same','shift5','same5','first'):
        row[g]=change(name,g)
    rows.append(row)
    print(name,*[round(x,3) for x in list(row.values())[1:]])
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for mode in ('history','whole'):
    for kind in ('long','short','tilt'):
        tag=f'{mode}_{kind}_'
        for g in ('shift','same'):
            print(tag,g,[round(change(tag+'0.5',g,f)-change(tag+'-0.5',g,f),2) for f in range(1,5)])
