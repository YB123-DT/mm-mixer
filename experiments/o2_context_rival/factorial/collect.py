from pathlib import Path
import torch,numpy as np,json,csv
def read(f):return json.loads(f.read_text())
old=Path('../O2_ContextRival_1217')
_,_,y,first=torch.load(old/'diag.pt',weights_only=True)['test']
doc=first.int().cumsum(0).numpy()-1
assert doc.max()==30
blocks=[]
rows=[]
for mode in ('full','order','shape','single','shuffle'):
    for s in [0,1,42]:
        p=Path('../O2_KDHigh_20261213/iemocap/T1_A1') if mode=='full' else (old if mode=='single' else Path('../O2_HistFact_1217_'+mode))/str(s)
        if mode!='full':assert (p/'verified').exists()
        d=p/'runs'/f'iemocap_O2_seed{s}'
        m=read(d/'best_test_metrics.json')
        a=read(d/'best_test_predictions.json')
        hist=read(d/'history.json')
        assert len(hist)==100 and m['weighted_f1']==max(r['weighted_f1'] for r in hist)
        np.testing.assert_array_equal(a['labels'],y.numpy())
        blocks.append(np.bincount(doc*36+y.numpy()*6+np.array(a['predictions']),minlength=31*36).reshape(31,6,6))
        rows.append([mode,s,m['epoch'],100*m['weighted_f1'],100*m['macro_f1'],100*m['accuracy']])
def wf(x):
    n=x.sum(-1)
    f=2*np.diagonal(x,axis1=-2,axis2=-1)/(n+x.sum(-2)).clip(1)
    return 100*(n*f).sum(-1)/n.sum(-1)
blocks=np.stack(blocks,1)
v=wf(blocks.sum(0)).reshape(5,3)
np.testing.assert_allclose(v.flatten(),[r[3] for r in rows])
with open('scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['mode','seed','epoch','wf1','macro','acc'])
    w.writerows(rows)
idx=np.random.default_rng(42).multinomial(31,np.ones(31)/31,size=3000)
boot=wf((idx@blocks.reshape(31,-1)).reshape(-1,5,3,6,6)).mean(2)
print(np.c_[v,v.mean(1),v.std(1,ddof=1)])
with open('contrasts.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['contrast','mean','lo','hi'])
    for label,c in [('full-order',[1,-1,0,0,0]),('full-shape',[1,0,-1,0,0]),('full-single',[1,0,0,-1,0]),('full-shuffle',[1,0,0,0,-1]),('rank_main',[.5,-.5,.5,-.5,0]),('shape_main',[.5,.5,-.5,-.5,0]),('interaction',[1,-1,-1,1,0])]:
        line=[label,np.mean(c@v),*np.percentile(boot@c,[2.5,97.5])]
        print(line)
        w.writerow(line)
