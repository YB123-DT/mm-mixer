"""Compare relative slot allocation at similar teacher confidence, within label-rival pairs."""
import torch,csv
torch.set_num_threads(1)
rows=[]
for ds in ['iemocap','meld','f1','f4']:
    for split in ['test']+(['dev'] if ds.startswith('f') else []):
        files=[torch.load(f'{ds}_{split}_{j}.pt',weights_only=True) for j in range(6)]
        y=files[0]['y']
        i=torch.arange(len(y))
        q=torch.stack([d['z'].softmax(-1) for d in files[:3]]).mean(0)
        tc=q.scatter(1,y[:,None],-1).argmax(1)
        for seed,student in zip((0,1,42),files[3:]):
            z=student['z']
            s=z.scatter(1,y[:,None],-torch.inf).argmax(1)
            valid=(q.argmax(1)==y)&(tc==s)
            bad=z.argmax(1)!=y
            def margin(d):return d['e'][i,:,y]-d['e'][i,:,s]
            teacher=torch.stack([margin(d) for d in files[:3]]).mean(0)
            gap=teacher-margin(student)
            rel=gap-gap.mean(1,keepdim=True)
            lead=rel[i,teacher.argmax(1)]
            for j in i[bad&valid]:
                candidates=i[valid&~bad&(y==y[j])&(s==s[j])]
                if not len(candidates):continue
                dist=(q[candidates]-q[j]).abs().sum(1)/2
                if dist.min()>.05:continue
                k=candidates[dist.argmin()]
                rows.append([ds,split,seed,float(dist.min()),float(lead[j]),float(lead[k]),float(rel[j].norm()),float(rel[k].norm())])
with open('matched.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('ds split seed tv lead_error lead_correct norm_error norm_correct'.split())
    w.writerows(rows)
