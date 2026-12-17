import csv,json
from pathlib import Path
def read(path):return json.loads(path.read_text())
with open('scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('ds seed old_epoch new_epoch old_wf1 new_wf1 delta'.split())
    for ds in ['iemocap','meld','f4']:
        for seed in (0,1,42):
            here=Path(f'{ds}_{seed}')
            if ds=='f4':
                def result(d):
                    info=read(d/'metrics.json')
                    assert len(info['val'])==50 and info['epoch']==1+max(range(50),key=lambda i:info['val'][i]['wf1'])
                    return info['epoch'],info['test']['wf1']
                base=Path('../O2_M3ED_20261213/f4')/f'kd_{seed}'
            else:
                def result(d):
                    folder=d/'runs'/f'{ds}_O2_seed{seed}'
                    info=read(folder/'best_test_metrics.json')
                    hist=read(folder/'history.json')
                    assert len(hist)==(100 if ds=='iemocap' else 50) and info['weighted_f1']==max(row['weighted_f1'] for row in hist)
                    return info['epoch'],info['weighted_f1']*100
                base=Path('../O2_KDHigh_20261213')/ds/'T1_A1'
            if ds=='f4' and not (here/'metrics.json').exists():continue
            if ds!='f4' and not list(here.glob('runs/*/status.json')):continue
            a,b=result(base)
            c,d=result(here)
            w.writerow([ds,seed,a,c,b,d,d-b])
