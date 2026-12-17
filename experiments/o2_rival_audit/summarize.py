import csv
from pathlib import Path
for ds in ['iemocap','meld','f1','f4']:
    rows=list(csv.DictReader(Path(ds+'.csv').open()))
    for split in ['train','test']:
        def group(g):
            rr=[r for r in rows if r['split']==split and r['group']==g]
            assert len(rr)==3
            return {k:sum(int(r[k]) for r in rr) for k in list(rr[0])[4:-1]}
        a,b,c,d,e=map(group,['all','error','conf_error','different_error','same_error'])
        def rate(x,k):return round(100*x[k]/x['n'],2) if x['n'] else None
        print(ds,split,*[rate(x,'different') for x in [a,b,c]],c['n'],d['n'],*[rate(d,k) for k in ['teacher_correct','teacher_prefers_y','slot_agree','agree_correct']],rate(e,'teacher_correct'),round(d['agree_correct']*100/b['n'],2))
