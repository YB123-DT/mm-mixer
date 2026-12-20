from pathlib import Path
import json,csv,numpy as np,sys
def read(f):return json.loads(f.read_text())
with open('runs.csv','w') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['dataset','variant','seed','epoch','peak_wf1','dev_selected_test'])
    for ds in ['iemocap','meld','f4']:
        for tag in ['P0','P1','P2','P3','A0','A2','A3','P4']:
            vals=[]
            for s in [0,1,42]:
                job=Path(f'{ds}_{tag}_{s}')
                if tag=='P4' and ds=='f4':
                    d=read(Path(f'../O2_M3ED_F4Peak_20261214/peak1.0_{s}/verified.json'))
                    assert d['reproduced'] and d['wf1']==max(d['test_curve'])
                    d['peak']=d['wf1']
                elif ds!='f4' and tag in ['P4','A0']:
                    src=Path(f'../O2_KDHigh_20261213/{ds}/T1_A1' if tag=='P4' else f'../O2_CountPure1219/{ds}/1/{s}')
                    job=src
                    b=read(job/f'runs/{ds}_O2_seed{s}/best_test_metrics.json')
                    d=dict(epoch=b['epoch'],peak=b['weighted_f1']*100)
                elif (job/'verified.json').exists():
                    d=read(job/'verified.json')
                    if ds=='f4':
                        curve=read(job/'curve.json')
                        assert len(curve)==50 and max(curve)==d['peak']
                elif 'partial' in sys.argv:continue
                else:raise RuntimeError(str(job))
                if ds!='f4':
                    h=read(job/f'runs/{ds}_O2_seed{s}/history.json')
                    assert len(h)==(100 if ds=='iemocap' else 50)
                    assert 100*max(r['weighted_f1'] for r in h)==d['peak']
                w.writerow([ds,tag,s,d['epoch'],d['peak'],d.get('val_selected','')])
                vals.append(d['peak'])
            if len(vals)==3:print(ds,tag,*np.round(vals,3),round(np.mean(vals),4),round(np.std(vals,ddof=1),4))
