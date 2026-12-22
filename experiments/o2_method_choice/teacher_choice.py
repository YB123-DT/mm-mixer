"""Compare rankings within each archived student protocol."""
import csv
import json
import numpy as np
from scipy.stats import spearmanr
from inputs import load_dataset, pairs, rival, dest

y,doc,use,D,keys,P,S,pool,human,_ = load_dataset('iemocap')
a = np.load('../mm_teacher_select1222/mm_teacher_select1222.npz')
np.testing.assert_array_equal(a['y'],y)
seeds = (0,1,42,43,44)
for k,seed in enumerate(seeds[:3]):
    np.testing.assert_allclose(a[f's{seed}'],P[k],atol=3e-5)
refs = [pairs(pool['cdcp'][s][1],use) for s in ('42','0','1')]
refs.append(pairs(pool['sdt']['archive'][1],use))
stage = json.loads((dest.parent.parent/'results/o2_kd_stages/results.json').read_text())['evaluation']
counts = {int(t[1]):float(t[-2].strip('(,')) for line in
          (dest.parent/'o2_count_pure/scores.txt').read_text().splitlines()
          if (t:=line.split())[0]=='iemocap' and t[1].isdigit()}
def evaluate(p):
    np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
    cm = np.bincount(6*y+p.argmax(1),minlength=36).reshape(6,6)
    n = cm.sum(1)
    wf = 100*(2*n*cm.diagonal()/(n+cm.sum(0))).sum()/len(y)
    r = rival(p)
    scores = [100*(human[i,r[i]].mean()-human[i,r[j]].mean()) for i,j in refs]
    return [wf,np.mean(scores),*scores]
with (dest/'teacher_choice.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('protocol,setting,student,teacher,PA,cdcp42,cdcp0,cdcp1,sdt'.split(','))
    for mode,settings in [('peak_count',range(1,6)),('final_epoch',[10,20,40,60,100])]:
        rows=[]
        for n in settings:
            if mode=='peak_count':
                p=np.mean([a[f's{s}'] for s in seeds[:n]],axis=0)
                student=counts[n]
            else:
                p=a[f'e{n}']
                student=stage[f'kd{n}']['mean']
            row=[student,*evaluate(p)]
            rows.append(row)
            w.writerow([mode,n,*np.round(row,5)])
        target,*metrics=np.array(rows).T
        print(mode,'Spearman',np.round([spearmanr(target,np.round(m,10)).statistic for m in metrics],3))
