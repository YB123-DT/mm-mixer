from pathlib import Path
import csv,json
import numpy as np
root=Path('results/o2_horizon')
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def select(data,**kwargs):
    return [r for r in data if all(r[k]==str(v) for k,v in kwargs.items())]
def field(rs,k):
    return np.array([float(r[k]) for r in rs])
def mass(rs):
    cur,n,f,d=[field(rs,k).sum() for k in ('current','near','far','lag')]
    total=cur+n+f
    return dict(current=100*cur/total,near=100*n/total,far=100*f/total,near_history=100*n/(n+f),mean_history_lag=d/(n+f))
data=read('mass.csv')
effects=read('effects.csv')
assert len(data)==12*48*5 and len(effects)==12*30
heads=[]
for g in ['all','shift','same','shift5','same5']:
    rs=select(data,group=g)
    print(g,np.round(list(mass(rs).values()),3))
    for layer in [1,2]:
        for m in 'TAV':
            group=select(rs,layer=layer,mod=m)
            for h in range(1,9):
                a=select(group,head=h)
                assert len(a)==12
                heads.append(dict(group=g,layer=layer,mod=m,head=h,**mass(a)))
            if g=='all':
                print(layer,m,field(heads[-8:],'near_history').round(1),field(heads[-8:],'mean_history_lag').round(1))
save('heads.csv',heads)
summary=[]
for cut in ['near','mid','far','remote','history']:
    for g in ('all','first','shift','same','shift5','same5'):
        rs=select(effects,cut=cut,group=g)
        assert len(rs)==12
        n,x,y,u,v=[int(field(rs,k).sum()) for k in ('n','base_err','err','fixed','broken')]
        assert x-y==u-v
        delta=field(rs,'wf1')-field(rs,'base')
        row=dict(cut=cut,group=g,n=n,err_before=x*100/n,err_after=y*100/n,err_delta=(y-x)*100/n,
                 fixed=u,broken=v,base=field(rs,'base').mean(),wf1=field(rs,'wf1').mean(),
                 delta=delta.mean(),losses=int((delta<0).sum()),
                 **{k:field(rs,k).mean() for k in list(rs[0])[-6:]})
        summary.append(row)
        if g=='all':
            print(cut,np.round(list(row.values())[8:],3),delta.reshape(4,3).mean(1).round(3))
        if g in ('shift','same','shift5','same5'):
            print(g,round(row['err_delta'],3),u,v)
save('summary.csv',summary)

strata=[]
for cut in ['near','mid','far','remote','history']:
    for fold in range(1,5):
        item=dict(cut=cut,fold=fold)
        for g in ['shift','same','shift5','same5']:
            r=select(effects,cut=cut,fold=fold,group=g)
            item[g]=100*(field(r,'err')-field(r,'base_err')).sum()/field(r,'n').sum()
        strata.append(item)
    print(cut,'shift minus same',np.round(field(strata[-4:],'shift')-field(strata[-4:],'same'),3))
save('by_session.csv',strata)
for head in (1,8):
    print(head,mass(select(data,group='all',head=head)))
