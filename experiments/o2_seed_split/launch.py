"""Queue only on verified devices 0 through 3, with independent logs."""
import json
import subprocess
import sys
import os
import time
from pathlib import Path

devices={0:'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',1:'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a'}
from itertools import product
assert Path('source_commit.txt').exists()
runs=Path('runs')
runs.mkdir(exist_ok=True)
Path('logs').mkdir(exist_ok=True)
seeds=(0,1,42)

def queue(tags):
    jobs=[t for t in tags if not (runs/t/'verify.json').exists()]
    active={}
    while jobs or active:
        for p in list(active):
            if p.poll() is not None:
                print('done',active.pop(p),p.returncode,flush=True)
        for idx,uid in devices.items():
            if not jobs or sum(j[0]==idx for j in active.values())>=(2 if idx<2 else 3):
                continue
            info=subprocess.check_output(['nvidia-smi','-i',str(idx),'--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            current,free,util=info.strip().split(', ')
            assert current==uid
            if int(free)<(6000 if idx<2 else 8000) or (int(util)>95 and not any(j[0]==idx for j in active.values())):
                continue
            tag=jobs.pop(0)
            with open('logs/'+tag+'.log','w') as log:
                p=subprocess.Popen([sys.executable,'-u','run.py',tag],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,
                    OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
            active[p]=(idx,tag)
            print('start',idx,uid,free,util,p.pid,tag,flush=True)
        time.sleep(1)
    assert all((runs/t/'verify.json').exists() for t in tags)

if __name__=='__main__':
    tags=[f'{a}-{b}-{c}-3' for a,b,c in product(seeds,repeat=3)]
    tags.sort(key=lambda t:len(set(t.split('-')[:3])))
    queue(tags+[f'{s}-{s}-{s}-4' for s in seeds])
