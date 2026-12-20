import numpy as np
import ast
for ds in ['iemocap','meld']:
    lines=open(ds+'.probe').read().splitlines()
    assert len(lines)==35
    raw=np.array([ast.literal_eval(x.split('base ')[1]) for x in lines if ' base ' in x])
    print(ds,'base',raw.mean(0).round(6))
    for scale in [.25,.5,1.]:
        def load(method):
            return np.array([list(map(float,x.split()[4:])) for x in lines if x.split()[2:4]==[method,str(scale)]])
        u=load('dialogue')
        v=load('iid')
        print(scale,'dialogue KL residualKL tempKL tempResidualKL',u.mean(0).round(6),'wins vs raw, temp, iid',*[np.sum(u[:,:2]<r,axis=0) for r in [raw,u[:,2:],v[:,:2]]])
