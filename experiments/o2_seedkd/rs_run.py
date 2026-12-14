"""Capacity-aware queue on biggpu, only physical GPUs 3,1,0,2."""
import os
from pathlib import Path
import subprocess
import sys
import time

jobs = [(ds,r,str(s)) for ds in ('iemocap','meld','f1','f4')
        for r in ('R1','R3','R2') if (ds,r)!=('iemocap','R1') for s in (0,1,42)]
jobs = [j for j in jobs if not Path('_'.join(j)+'.exit').exists()]
active = {}
assert len(jobs)<=33
while active or jobs:
    for proc,(gpu,name) in list(active.items()):
        if proc.poll() is not None:
            print(time.ctime(),name,proc.returncode,flush=True)
            Path(name+'.exit').write_text(str(proc.returncode))
            del active[proc]
            if proc.returncode:
                jobs.clear()
    for gpu in (3,1,0,2):
        if not jobs:
            break
        count = sum(g==gpu for g,_ in active.values())
        if count>=2:
            continue
        uid,free,util = subprocess.check_output(['nvidia-smi','-i',str(gpu),
            '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        required = 2800 if jobs[0][0]=='iemocap' else 2100
        if int(free)<required or (count and (int(util)>85 or int(free)<5000)) or (gpu==2 and int(util)>80):
            continue
        ds,r,s = jobs.pop(0)
        name = f'{ds}_{r}_{s}'
        args = ['folds',r,s] if ds=='iemocap' else ['cross_stage',ds,r,s]
        cmd = [sys.executable,'-m','experiments.o2_seedkd.'+args[0],*args[1:]]
        with open(name+'.log','x') as log:
            p = subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),stdout=log,stderr=subprocess.STDOUT)
        active[p]=(gpu,name)
        print(time.ctime(),gpu,uid,free,util,name,p.pid,flush=True)
    time.sleep(6)
assert len(list(Path().glob('*.exit')))==33 and all(p.read_text()=='0' for p in Path().glob('*.exit'))
