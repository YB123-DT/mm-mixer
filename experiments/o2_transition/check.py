import numpy as np
for ds in ['iemocap','meld','f4']:
    d=np.load('../mm_probe_1218/'+ds+'.npz')
    y=d['y']
    last={}
    pairs=[]
    for i,key in enumerate(zip(np.repeat(np.arange(len(d['lengths'])),d['lengths']),d['s'])):
        j=last.get(key)
        if j is not None and y[i]!=y[j]: pairs.append((i,j))
        last[key]=i
    i,j=np.array(pairs).T
    for name,p in zip(['teacher','student'],np.split(d['p'],2)):
        z=np.log(p.astype(float))
        x=z[:,i,y[i]]-z[:,i,y[j]]
        h=z[:,j,y[j]]-z[:,j,y[i]]
        miss=x<0
        print(ds,name,'shift pairs',len(i),'current loses to previous class',miss.sum(),'sum positive',((x+h)[miss]>0).sum(),'sum > 2.2',((x+h)[miss]>2.2).sum(),'all shift errors',(z[:,i].argmax(2)!=y[i]).sum())
