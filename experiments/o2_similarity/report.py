from pathlib import Path
import csv
from statistics import mean

root=Path('results/o2_similarity')
def read(file):
    with (root/file).open() as f:
        return list(csv.DictReader(f))

pairs=read('pairs.csv')
assert len(pairs)==276
def summarize(group):
    def total(k):
        return sum(int(r[k]) for r in group)
    def ratio(k,d):
        return round(100*total(k)/total(d),3)
    assert all(int(r['common'])+int(r['rescued'])==int(r['errors']) for r in group)
    assert all(int(r['common'])+int(r['broken'])==int(r['other_errors']) for r in group)
    return dict(cka=round(mean(float(r['cka']) for r in group),4),
                within=round(mean(float(r['within']) for r in group),4),
                shared=ratio('common','errors'),jaccard=ratio('common','union'),
                identical=ratio('identical_wrong','common'),disagree=ratio('disagree','n'),
                rescued=ratio('rescued','n'),broken=ratio('broken','n'),
                oracle_acc=round(100-ratio('common','n'),3))
summary=[]
for m in sorted({r['mode'] for r in pairs}):
    for same in (True,False):
        g=[r for r in pairs if r['mode']==m and (r['seed']==r['other'])==same]
        if not g:
            continue
        assert len(g)==(12 if same else 24)
        summary.append(dict(mode=m,same_seed=same,**summarize(g)))
        print(m,same,*list(summary[-1].values())[2:])
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
    w.writeheader()
    w.writerows(summary)
oracle=read('oracle.csv')
for key in sorted({r['group'] for r in oracle}):
    group=[r for r in oracle if r['group']==key]
    n,errors,missed,identical=[sum(int(r[k]) for r in group) for k in ('n','errors','missed','same_wrong')]
    assert n==17430*(21 if key=="trios" else 1)
    print(key,n,errors,missed,identical,round(100-100*errors/n,3),round(100-100*missed/n,3),round(100*missed/errors,2))
