"""Stagger launches on healthy UUIDs and reuse only verified completed runs."""
from pathlib import Path
import subprocess as sp
import time
import os
import sys
import concurrent.futures as futures
import itertools
import hashlib
from collections import deque

os.environ.update(PYTHONPATH=str(Path('code').resolve()),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from grid import GRID, EXTEND, DS, reused, kd

def run(action,name,seed,gpu=''):
    log=Path('logs')/f'{action}_{name}_{seed}'
    with log.open('w') as f:
        proc=sp.Popen([sys.executable,'grid.py',action,name,str(seed)],stdout=f,stderr=sp.STDOUT,
                      env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
        with open('jobs.txt','a') as jobs:
            print(time.strftime('%FT%TZ',time.gmtime()),action,name,seed,gpu or 'cpu',proc.pid,file=jobs)
        if proc.wait():
            raise RuntimeError(log)


if __name__=='__main__':
    files=['kd.py','grid.py','grid_launch.py']
    Path('manifest.txt').write_text(''.join(f'{hashlib.sha256(Path(f).read_bytes()).hexdigest()}  {f}\n' for f in files))
    sp.run([sys.executable,'grid.py','prepare'],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    probes = (('T0.5_A0.8','T0.75_A0.9','T1_A1','T1.5_A0.8','T2_A1')
              if EXTEND else ('T0.5_A0.1','T0.75_A0.3','T1_A0.5','T1.5_A0.7','T2_A0.3'))
    with futures.ThreadPoolExecutor(5) as pool:
        checks=[pool.submit(run,'check',name,0) for name in probes]
        for c in checks:
            c.result()
    print('gradient checks passed',flush=True)
    waiting=deque((name,s) for name,s in itertools.product(GRID,kd.SEEDS) if not reused(name))
    active={}
    checks=[]
    with futures.ThreadPoolExecutor(16) as trainers, futures.ThreadPoolExecutor(5) as testers:
        for name in GRID:
            if reused(name) and not (DS=='iemocap' and EXTEND):
                for seed in kd.SEEDS:
                    checks.append(testers.submit(run,'verify',name,seed))
        while waiting or active:
            for task in list(active):
                if task.done():
                    gpu,name,s=active.pop(task)
                    task.result()
                    checks.append(testers.submit(run,'verify',name,s))
            launched=False
            for gpu,limit in ((2,5),(3,5),(0,3),(1,3)):
                if not waiting or sum(a[0]==gpu for a in active.values())>=limit:
                    continue
                info=sp.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
                uuid,free=info.strip().split(', ')
                if int(free)<3100:
                    continue
                name,s=waiting.popleft()
                task=trainers.submit(run,'train',name,s,uuid)
                active[task]=(gpu,name,s)
                launched=True
                print(gpu,uuid,free,name,s,flush=True)
                time.sleep(1.5)
            if not launched:
                time.sleep(3)
        for task in checks:
            task.result()
    print('complete',flush=True)
