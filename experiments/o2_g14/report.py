import csv,statistics as st
from pathlib import Path
scores=list(csv.DictReader(Path('scores.csv').open()))
def values(ds,m,k):
    part=[r for r in scores if r['dataset']==ds and r['mode']==m]
    assert [r['seed'] for r in part]==['0','1','42']
    return [float(r[k]) for r in part]
def pm(v):return f'{st.mean(v):.2f} ± {st.stdev(v):.2f}'
print('# G0–G4 · Three-seed O2 student results\n\n| Dataset | Variant | WF1 | ΔWF1 | Macro-F1 | ΔMacro | Fear F1 (M3ED) | Selected epochs (0/1/42) |\n|---|---|---|---|---|---|---|---|')
change={}
for ds in ('iemocap','meld','f4'):
    for m in ('G0','G1','G2','G3','G4'):
        def v(k):return values(ds,m,k)
        def diff(k):return [a-b for a,b in zip(v(k),values(ds,'G0',k))]
        w,a=map(diff,['wf1','macro'])
        change[ds,m]=(st.mean(w),st.mean(a),min(a))
        print('|',ds,'|',m,'|',pm(v('wf1')),'|',f'{st.mean(w):+.3f}','|',pm(v('macro')),'|',f'{st.mean(a):+.3f}','|',pm(v('fear_f4')) if ds=='f4' else '—','|','/'.join(str(int(x)) for x in v('epoch')),'|')
for m in ['G1','G2']:
    c=[change[d,m] for d in ['iemocap','meld','f4']]
    print('\n',m,'passes G5 screen:',all(x>0 for x,y,z in c) or (all(x>=0 for x,y,z in c) and any(y>=.5 and z>0 for x,y,z in c)))
