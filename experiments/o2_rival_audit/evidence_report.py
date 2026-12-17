import csv
from pathlib import Path
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
rows=[]
def report(ds,split):
    files=[torch.load(f'{ds}_{split}_{j}.pt',weights_only=True) for j in range(6)]
    y=files[0]['y']
    assert all(torch.equal(d['y'],y) and torch.equal(d['lens'],files[0]['lens']) for d in files)
    i=torch.arange(len(y))
    def rival(p):return p.scatter(1,y[:,None],-1).argmax(1)
    q=torch.stack([d['z'].softmax(-1) for d in files[:3]]).mean(0)
    tc=rival(q)
    good=q.argmax(1)==y
    for seed,student in zip((0,1,42),files[3:]):
        p=student['z'].softmax(-1)
        s=rival(p)
        bad=p.argmax(1)!=y
        diff=s!=tc
        def margin(z):return z[i,...,y]-z[i,...,s]
        def stack(key):return torch.stack([margin(d[key]) for d in files[:3]])
        t=stack('e')
        u=margin(student['e'])
        m=t.mean(0)
        dom=t.argmax(2)
        agree=(dom==dom[0]).all(0)
        pos=t.amax(2).amin(0)>0
        top=m.argmax(1)
        z=stack('z')
        drops=torch.stack([(z-stack(k)).mean(0) for k in ['t','a','v','history']],1)
        for d in files:
            torch.testing.assert_close(margin(d['e']).sum(1)+d['b'][y]-d['b'][s],margin(d['z']),atol=4e-5,rtol=1e-5)
        gap=m-u
        centered=gap-gap.mean(1,keepdim=True)
        groups=dict(all=y>=0,error=bad,mismatch=diff,error_diff=bad&diff,both_right=good&~bad,
                    rescue=good&bad,both_wrong=~good&bad,student_win=~good&~bad,
                    rescue_same=good&bad&~diff,rescue_consensus=good&bad&agree&pos)
        for g,a in groups.items():
            r=dict(ds=ds,split=split,seed=seed,group=g,n=int(a.sum()))
            def add(k,x):
                r[k]=float(x[a].double().mean()) if r['n'] else None
            for k,x in dict(mismatch=diff,qy=q[i,y],qt=q[i,tc],qs=q[i,s],teacher_acc=good,
                    agree=agree,positive_agree=agree&pos,student_top_diff=u.argmax(1)!=top,
                    lead_flip=(m[i,top]>0)&(u[i,top]<=0),l2=gap.norm(dim=1),
                    centered_l2=centered.norm(dim=1),cos=F.cosine_similarity(m,u),
                    margin=z.mean(0),student_margin=margin(student['z']),drop_history=drops[:,3]).items():add(k,x)
            for j,k in enumerate('tav'):
                for name,x in dict(teacher=m[:,j],student=u[:,j],centered_gap=centered[:,j],
                       top=top==j,individual_top=(dom==j).float().mean(0),unanimous=agree&(top==j),
                       drop=drops[:,j],abs_drop=drops[:,j].abs(),positive_drop=drops[:,j]>0,
                       most_drop=drops[:,:3].argmax(1)==j).items():add(name+'_'+k,x)
            rows.append(r)
for ds in ['iemocap','meld','f1','f4']:
    for split in ['train','test']+(['dev'] if ds.startswith('f') else []):report(ds,split)
def write(path,records):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)
write('by_seed.csv',rows)
pool=[]
for key in dict.fromkeys((r['ds'],r['split'],r['group']) for r in rows):
    part=[r for r in rows if (r['ds'],r['split'],r['group'])==key]
    n=sum(r['n'] for r in part)
    a=dict(zip(['ds','split','group'],key),n=n)
    for k in list(rows[0])[5:]:a[k]=sum((r[k] or 0)*r['n'] for r in part)/n if n else None
    pool.append(a)
write('pooled.csv',pool)
