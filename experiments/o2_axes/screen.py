"""No test metrics enter the diagnostic decision."""
import json
from pathlib import Path
import numpy as np


def screen(runs):
    assert len(runs)==6
    stages=list(runs[0]['spectra'])
    chosen=[]
    qs=[k for k in runs[0]['train']['scores'] if k.split('_')[0] in ('1','2','12')]
    assert len(qs)==21
    def delta(r,k):
        z=r['train']['scores']
        return z[k]-z['O2']
    best=max(qs,key=lambda k:np.mean([delta(r,k) for r in runs]))
    if max(np.mean([abs(delta(r,k)) for r in runs]) for k in qs if k.count('H')==1)>=.1:
        chosen.append(best)
    print('Best train substitution',best,np.mean([delta(r,best) for r in runs]))
    for ds in ('iemocap','meld'):
        a=[r for r in runs if r['ds']==ds]
        assert [r['seed'] for r in a]==[0,1,42]
        sim=np.array([r['train']['att'] for r in a])[...,1].mean((0,3))
        print(ds,'cosine',sim.round(3))
        if sim.min()<.9:
            chosen.append('joint')
        for s in stages:
            rank=np.mean([r['spectra'][s]['r95'] for r in a])
            change=np.mean([delta(r,s+'_128') for r in a])
            print(s,rank,change)
            if rank<=128 and change>=-.5:
                chosen.append('rank')
        cka=np.mean([r['train']['cka'] for r in a])
        diff=np.mean([delta(r,'shared') for r in a])
        print('share',cka,diff)
        if cka>=.8 and diff>=-1:
            chosen.append('share')
    return list(dict.fromkeys(chosen))


if __name__=='__main__':
    plans=screen(json.loads(Path('diag.json').read_text())['runs'])
    Path('plan.json').write_text(json.dumps(plans)+'\n')
    print(plans)
