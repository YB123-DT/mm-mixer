from pathlib import Path
import csv,json
import numpy as np

root=Path('results/o2_ce_groups')
rows=[]
grad=[]
for ds in ('iemocap','meld'):
    for seed in (0,1,42):
        data=json.loads((root/f'{ds}_{seed}.json').read_text())
        for split in ('train','test'):
            parts=data[split]
            n,ce,err=[np.sum([b[k] for b in parts],0) for k in ('n','ce','error_norm')]
            assert n.sum()==dict(iemocap=dict(train=5810,test=1623),meld=dict(train=11098,test=2610))[ds][split]
            for i,name in enumerate(data['groups']):
                rows.append(dict(ds=ds,seed=seed,split=split,group=name,count=int(n[i]),pct=100*n[i]/n.sum(),
                                 ce=ce[i]/n[i],ce_share=100*ce[i]/ce.sum(),logit_grad=err[i]/n[i]))
            if split=='test':
                continue
            for k,mat in data['total_gram'].items():
                G=np.array(mat)
                v=np.diag(G)
                rest=G.sum()-2*G[1].sum()+v[1]
                cos=(G[1].sum()-v[1])/np.sqrt(v[1]*rest)
                blocks=[np.array(b['grad'][k]['gram']) for b in parts if b['n'][1]]
                errmax=max(b['grad'][k]['error'] for b in parts)
                assert errmax<1e-4
                grad.append(dict(ds=ds,seed=seed,param=k,cos_rest=cos,projection_pct=100*G[1].sum()/G.sum(),
                                 norm_share_pct=100*np.sqrt(v[1])/np.sqrt(v).sum(),
                                 conflict_rest=sum(m[1].sum()<m[1,1] for m in blocks),
                                 conflict_total=sum(m[1].sum()<0 for m in blocks),batches=len(blocks),maxerror=errmax))
for filename,records in [('groups',rows),('gradients',grad)]:
    with (root/f'{filename}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
for ds in ('iemocap','meld'):
    for split in ('train','test'):
        for g in data['groups']:
            r=[x for x in rows if (x['ds'],x['split'],x['group'])==(ds,split,g)]
            print(ds,split,g,*(round(np.mean([x[k] for x in r]),4) for k in ('count','pct','ce','ce_share','logit_grad')))
    for k in data['total_gram']:
        r=[x for x in grad if x['ds']==ds and x['param']==k]
        print(ds,k,[[round(x[q],3) for x in r] for q in ('cos_rest','projection_pct','norm_share_pct','conflict_rest','conflict_total','batches')])
matched=[]
for ds in ('iemocap','meld'):
    for seed in (0,1,42):
        t=json.loads((root/f'{ds}_{seed}.json').read_text())
        c=json.loads((root/f'control_{ds}_{seed}.json').read_text())
        for layer in (1,2):
            a=np.array(t['total_gram'][f'M{layer}value'])
            z=c[str(layer)]
            matched.append(dict(ds=ds,seed=seed,layer=layer,raw=a[1,2]/np.sqrt(a[1,1]*a[2,2]),
                                supported=z[0][1],control=z[2][3],gap=z[0][1]-z[2][3],
                                n_rescued=c['matched'][0],n_hurt=c['matched'][1],
                                ess_correct=c['ess'][2],ess_wrong=c['ess'][3]))
with (root/'matched.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(matched[0]),lineterminator=chr(10))
    w.writeheader()
    w.writerows(matched)
for ds in ('iemocap','meld'):
    for layer in (1,2):
        print(ds,layer,*(round(np.mean([r[k] for r in matched if r['ds']==ds and r['layer']==layer]),4)
                        for k in ('raw','supported','control','gap')))
