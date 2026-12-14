"""Capacity-aware queue on biggpu, only physical GPUs 3,1,0."""
import os
from pathlib import Path
import subprocess
import sys
import time

wide = "--wide" in sys.argv
modes = ("both384","past384") if wide else ("fr","both","past","ff")
large = '--30m' in sys.argv
if large:
    modes = ('both992', 'past992')
jobs = [(ds,m,str(s)) for ds in ('iemocap','meld')
        for m in modes for s in (0,1,42)]
jobs = [j for j in jobs if not Path('_'.join(j)+'.exit').exists()]
active = {}
assert len(jobs)<=24
while active or jobs:
    for proc,(gpu,name) in list(active.items()):
        if proc.poll() is not None:
            print(time.ctime(),name,proc.returncode,flush=True)
            Path(name+'.exit').write_text(str(proc.returncode))
            del active[proc]
            if proc.returncode:
                jobs.clear()
    for gpu in (3,1,0):
        if not jobs:
            break
        count = sum(g==gpu for g,_ in active.values())
        if count>=2:
            continue
        uid,free,util = subprocess.check_output(['nvidia-smi','-i',str(gpu),
            '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        required = 4500 if jobs[0][0]=='iemocap' else 3000
        if large:
            required = 8400 if jobs[0][0]=='iemocap' else 5200
            if count and (gpu != 3 or int(free)<12500):
                continue
        if int(free)<required or (count and (int(util)>85 or int(free)<6500)):
            continue
        ds,r,s = jobs.pop(0)
        name = f'{ds}_{r}_{s}'
        cmd = [sys.executable,'-m','experiments.o2_parallel.run',ds,r,s]
        with open(name+'.log','x') as log:
            p = subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),stdout=log,stderr=subprocess.STDOUT)
        active[p]=(gpu,name)
        print(time.ctime(),gpu,uid,free,util,name,p.pid,flush=True)
    time.sleep(6)
assert len(list(Path().glob('*.exit')))==len(modes)*6 and all(p.read_text()=='0' for p in Path().glob('*.exit'))
