from pathlib import Path
import json,numpy as np,csv
def read(p):return json.loads(p.read_text())
with open('scores.csv','w') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['dataset','teacher','teacher_epoch','teacher_wf1','student0','student1','student42','mean','sd'])
    for ds in ['iemocap','meld']:
        pool=Path('../O2_KDCountI_20261213' if ds=='iemocap' else '../O2_KDCount_20261213')
        matrix=[]
        for k in [0,1,42,43,44,'mean3']:
            if k=='mean3':
                teacher={}
            else:
                teacher=read(pool/f'base/{ds}_O2_seed{k}/best_test_metrics.json')
            row=[]
            for s in [0,1,42]:
                base=Path(ds)/str(k)/str(s)
                if k==0:base=Path('../O2_CountPure1219')/ds/'1'/str(s)
                if k=='mean3':base=Path('../O2_KDHigh_20261213')/ds/'T1_A1'
                else:assert (base/'verified').exists()
                d=base/f'runs/{ds}_O2_seed{s}'
                best=read(d/'best_test_metrics.json')
                hist=read(d/'history.json')
                assert len(hist)==(100 if ds=='iemocap' else 50)
                assert best['weighted_f1']==max(r['weighted_f1'] for r in hist)
                row.append(100*best['weighted_f1'])
            w.writerow([ds,k,teacher.get('epoch',''),round(100*teacher['weighted_f1'],4) if teacher else '',*[round(v,4) for v in row+[np.mean(row),np.std(row,ddof=1)]]])
            matrix.append(row)
        x=np.array(matrix[:-1])
        print(ds,'single grand mean, teacher SD, student SD of column means, mean3 advantage',np.round([x.mean(),x.mean(1).std(ddof=1),x.mean(0).std(ddof=1),np.mean(matrix[-1])-x.mean()],4))
        print('3-teacher minus matched three singles',np.round(np.array(matrix[-1])-x[:3].mean(0),4))
