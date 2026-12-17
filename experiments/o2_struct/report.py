import csv,statistics
from pathlib import Path
def read(name):return list(csv.DictReader(Path(name+'.csv').open()))
def fmt(x):return f'{statistics.mean(x):.2f} ± {statistics.stdev(x):.2f}'
print('# Three-seed O2 structure KD\n\n| Data | KL | KL + geometry | Difference | Student 0 / 1 / 42 |\n|---|---|---|---|---|')
for ds in ('iemocap','meld','f4'):
    r=[x for x in read('scores') if x['ds']==ds]
    assert [x['seed'] for x in r]==['0','1','42']
    a,b=[[float(x[key]) for x in r] for key in ['old_wf1','new_wf1']]
    print('|',ds,'|',fmt(a),'|',fmt(b),'|',round(statistics.mean(b)-statistics.mean(a),3),'|',' / '.join(f'{x:.2f}' for x in b),'|')
print('\n| Data | Split | Geometry raw / partial | S0 / S1 partial | O0 / O1 partial | Gate0 / Gate1 partial |\n|---|---|---|---|---|---|')
for ds in ('iemocap','meld','f4'):
    for split in ('train','dev','test'):
        r={x['metric']:x for x in read(ds) if x['split']==split}
        if not r:continue
        def pair(keys):return ' / '.join(f"{float(r[k]['residual']):.3f}" for k in keys)
        print('|',ds,'|',split,'|',round(float(r['geometry']['raw']),3),'/',pair(['geometry']),'|',pair(['S0_lag','S1_lag']),'|',pair(['O0_lag','O1_lag']),'|',pair(['gate0','gate1']),'|')
