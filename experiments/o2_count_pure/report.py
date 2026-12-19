from pathlib import Path
import json,statistics
def read(p):return json.loads(p.read_text())
for ds in ['iemocap','meld']:
 arc=Path('../O2_KDHigh_20261213')/ds/'T1_A1'
 for group in ['3','5','2','stop','4','1','confidence','class']:
    scores=[]
    progress=[]
    for s in [0,1,42]:
        src=arc if group=='3' else Path(ds)/group/str(s)
        key=Path('runs')/f'{ds}_O2_seed{s}'
        p=src/key
        if not (p/'history.json').exists():continue
        h=read(p/'history.json')
        if group!='3' and not (src/'verified').exists():
            progress.append((s,len(h)))
            continue
        assert len(h)==(100 if ds=='iemocap' else 50)
        cfg=read(p/'config.json')
        ref=read(arc/key/'config.json')
        for k in ['model','parameter_count','train_dialogue_ids','test_dialogue_ids','pickle_sha256']:
            assert cfg[k]==ref[k]
        for k in ref['training']:
            if k not in ['output','kd_meta']:assert ref['training'][k]==cfg['training'][k],k
        best=max(h,key=lambda x:x['weighted_f1'])
        assert best['weighted_f1']==read(p/'best_test_predictions.json')['weighted_f1']
        scores.append(100*best['weighted_f1'])
    if scores or progress:print(ds,group,[round(x,4) for x in scores],progress, (round(statistics.mean(scores),4),round(statistics.stdev(scores),4)) if len(scores)==3 else '')
