import numpy as np
for file in ['matched','scores','order','exchange','symmetric']:
    groups={}
    for line in open(file+'.txt'):
        ds,s,k,*v=line.split()
        groups.setdefault((ds,k),[]).append(list(map(float,v)))
    assert len(groups)==(6 if file in ('exchange','symmetric') else 5)
    for key,rows in groups.items():
        assert len(rows)==3
        print(file,*key,np.mean(rows,0).round(5))
