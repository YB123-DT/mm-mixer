import csv
import numpy as np
from pathlib import Path
for name,fields,metrics in [('audit','dataset method','n strict both advantage'),('annotation','dataset','single full exchange direct rescue harm'),('annotation','dataset model','single full exchange direct rescue harm'),('selection','dataset ref policy','wf1 hit js disputed_acc'),('review','dataset budget policy','base precision error')]:
    rows=list(csv.DictReader(open(Path(__file__).with_name(name+'.csv'))))
    print(fields,metrics)
    groups={}
    for r in rows:
        if r.get('method','').startswith('random'): r['method']='random'
        key=tuple(r[x] for x in fields.split())
        groups.setdefault(key,[]).append([float(r[x]) for x in metrics.split()])
    for k,v in groups.items(): print(*k,*np.round(np.mean(v,0),3))
