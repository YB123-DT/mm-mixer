"""Summarize reloaded 100-epoch runs, retaining each matched seed."""
import csv,json,statistics
from pathlib import Path

seeds=[0,1,42]
def read(d,s,k):
    folder=Path(d)
    assert (folder/'verified').is_file()
    data=json.loads((folder/'best.json').read_text())
    curve=[json.loads(row) for row in (folder/'curve.jsonl').read_text().splitlines()]
    assert [r[0] for r in curve]==list(range(1,101))
    scores=[r[2][k] for r in curve]
    assert data['wf1'][str(s)]==max(scores)
    assert data['epochs'][str(s)]==scores.index(max(scores))+1
    return 100*max(scores)
assert Path('complete').is_file()
rows=list(csv.DictReader(open('../O2_JointPeak1219/peak.csv')))
groups={}
for arm in ['original','0','1','2']:
    if arm in ['1','2']:
        t=[read(f'teacher_{arm}_0',s,k) for k,s in enumerate(seeds)] if not Path('independent.sh').exists() else [read(f'teacher_{arm}_{s}',s,0) for s in seeds]
        u=[read(f'student_{arm}_{s}',s,0) for s in seeds]
    else:
        records=[r for r in rows if r['arm']==arm]
        assert [int(r['seed']) for r in records]==seeds
        t,u=([float(r[field]) for r in records] for field in ['teacher_wf1','student_wf1'])
    groups[arm]=u
    print(arm,'teacher mean',round(statistics.mean(t),3),'students',*[round(v,3) for v in u],'mean, SD',round(statistics.mean(u),3),round(statistics.stdev(u),3))
for control in ['original','0','2']:
    print('real minus',control,*[round(a-b,3) for a,b in zip(groups['1'],groups[control])])
