import csv
from collections import Counter
import numpy as np
from pathlib import Path
for file,fields,values in [('summary','ds method','wf1 hit js full single gain'),('selection','ds width policy','wf1 hit js full gain')]:
    with open(Path(__file__).with_name(file+'.csv')) as f:rows=list(csv.DictReader(f))
    assert len(rows)==(72 if file=='summary' else 6400)
    print(fields,values)
    groups={}
    for r in rows:
        key=tuple(r[x] for x in fields.split())
        groups.setdefault(key,[]).append(r)
    for k,v in groups.items():
        x=np.array([[float(r[t]) for t in values.split()] for r in v])
        print(*k,*np.round(x.mean(0),3),Counter(r['method'] for r in v) if file=='selection' else '')
