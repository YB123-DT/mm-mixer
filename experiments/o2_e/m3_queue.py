import os
from pathlib import Path
import subprocess
import sys
import time

pending = [(ds,'prepare',0) for ds in ('f1','f4')]
active = {}
while pending or active:
    for proc,(gpu,job) in list(active.items()):
        if proc.poll() is None:
            continue
        del active[proc]
        print(time.ctime(),job,proc.returncode,flush=True)
        assert proc.returncode == 0, job
        if job[1]=='prepare':
            pending.extend((job[0],m,s) for s in (0,1,42) for m in ('E1','E2','E3','E4','E5'))
            pending.sort(key=lambda x:(x[2],x[1],x[0]))
    for gpu in (2,0,1,5,7,6):
        if not pending or sum(g==gpu for g,_ in active.values())>=2:
            continue
        uid,free,util = subprocess.check_output(['nvidia-smi','-i',str(gpu),
            '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        if int(free)<4400 or int(util)>93:
            continue
        job = pending.pop(0)
        path = Path('_'.join(map(str,job)))
        path.mkdir()
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=uid,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (path/'run.log').open('x') as log:
            proc = subprocess.Popen([sys.executable,'-u','m3.py',*map(str,job)],env=env,stdout=log,stderr=subprocess.STDOUT)
        active[proc] = gpu,job
        print(time.ctime(),job,gpu,uid,proc.pid,flush=True)
    time.sleep(4)
assert len(list(Path('.').glob('*/verified.json')))==30
