import csv,sys,re
from collections import Counter
from pathlib import Path
from statistics import mean
root=Path('results/o2_consensus')
names='Happiness Sadness Neutral Anger Excited Frustration'.split()
codes='hap sad neu ang exc fru'.split()
ann={}
for p in Path(sys.argv[2]).glob('Session[1-4]/dialog/EmoEvaluation/*.txt'):
    for line in p.read_text(errors='replace').splitlines():
        if line.startswith('['):
            _,uid,label,_=line.split('\t')
            ann[uid]=(label,[])
        elif line.startswith('C-'):
            ann[uid][1].append(set(re.split(r';\s*',line.split('\t')[1].strip()))-{''})
data=list(csv.DictReader(open(sys.argv[1])))
assert len(set(r['uid'] for r in data))==5810
for r in data:
    label,v=ann[r['uid']]
    assert (codes[int(r['y'])]==label or (label=='xxx' and r['y']=='0')) and v
    r['xxx']=label=='xxx'
    r['true'],r['guess']=[names[int(r[k])] for k in ('y','pred')]
    r['unanimous']=all(r['true'] in s for s in v)
    r['exclusive']=all({r['true']}==s for s in v)
    r['endorsed']=any(r['guess'] in s for s in v)
    r['major2']=float(r['top2'])>.5
    r['all2']=float(r['top2'])==1
    r['high']=float(r['conf'])>=.75
    for m in ['T','A','V','TAV']:
        r[m+'ok']=r[m]==r['y']
    r['any_ok']=any(r[m+'ok'] for m in ['T','A','V','TAV'])
hard=[r for r in data if r['group']=='hard']
assert len(hard)==731
def report(name,rows):
    return dict(group=name,n=len(rows),**{k:sum(r[k] for r in rows) for k in
           'unanimous exclusive endorsed major2 all2 high Tok Aok Vok TAVok any_ok'.split()},
           top2=round(mean(float(r['top2']) for r in rows),5),conf=round(mean(float(r['conf']) for r in rows),5))
out=[report('total',data)]+[report(g,[r for r in data if r['group']==g]) for g in ['hard','split_wrong','mixed','easy']]
for k in ['xxx','unanimous','exclusive','endorsed','major2','high','any_ok','shift','fold']:
    for val in sorted(set(r[k] for r in hard)):
        out.append(report(f'{k}={val}',[r for r in hard if r[k]==val]))
for a,b in Counter((r['true'],r['guess']) for r in hard).keys():
    out.append(report(a+'->'+b,[r for r in hard if (r['true'],r['guess'])==(a,b)]))
with (root/'audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    w.writeheader();w.writerows(out)
for j in ['-1','0','1']:
    print(j,sum(r['shift']==j for r in data))
# Preserve fold, target and prediction frequencies while breaking item-level alignment.
for r in data:
    r['votes']=set.union(*ann[r['uid']][1])
expected=0
for key in {(r['fold'],r['y']) for r in hard}:
    g=[r for r in hard if (r['fold'],r['y'])==key]
    counts=Counter(r['guess'] for r in g)
    expected+=sum(sum(counts[v] for v in r['votes']) for r in g)/len(g)
print('vote agreement expected count',expected)
assert sum(r['xxx'] for r in data)==52
