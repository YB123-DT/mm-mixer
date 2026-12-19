from pathlib import Path
import csv,statistics as st
rows=list(csv.DictReader(Path('scores.csv').open()))
assert len(rows)==15
def group(mode,key='peak_wf1'):
    g=[r for r in rows if r['mode']==mode]
    assert [int(r['seed']) for r in g]==[0,1,42]
    return [float(r[key]) for r in g]
for mode in ['full','shuffle','single','cross','random']:
    v=group(mode)
    print(mode,*(round(x,3) for x in v),'mean',round(st.mean(v),4),'sd',round(st.stdev(v),4),'matched epoch',round(st.mean(group(mode,'at_reference_epoch')),4))
for mode in ['full','single','shuffle','random']:
    print('cross -',mode,[round(x-y,4) for x,y in zip(group('cross'),group(mode))])
