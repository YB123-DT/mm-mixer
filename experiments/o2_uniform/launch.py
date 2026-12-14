"""Run in a fresh biggpu snapshot with a prepared subdirectory per dataset."""
from pathlib import Path
import os
import time
import subprocess
import sys

jobs=[(ds,s) for ds in ('iemocap','meld') for s in (0,1,42)]
assert all(Path(ds,'ready').exists() for ds,_ in jobs)
active={}
while jobs or active:
    for p,(dev,ds,s) in list(active.items()):
        if p.poll() is None:
            continue
        del active[p]
        assert p.returncode==0,(ds,s,p.returncode)
        if dev is None:
            Path(ds,f'{s}.verified').touch()
        else:
            jobs.insert(0,(ds,s,'verify'))
    for gpu in (None,2,0,1,3):
        count=sum(gpu==v[0] for v in active.values())
        if count>=2:
            continue
        job=next((j for j in jobs if (len(j)==3)==(gpu is None)),None)
        if job is None:
            continue
        ds,seed=job[:2]
        uid=''
        if gpu is not None:
            uid,mem,load=subprocess.check_output(['nvidia-smi','-i',str(gpu),
                '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            if int(mem)<5000 or int(load)>92:
                continue
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,PYTHONPATH=str(Path(ds,'code').absolute()),
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        stage='verify' if gpu is None else 'train'
        with Path(ds,f'{stage}_{seed}.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'../uniform.py',ds,stage,str(seed)],cwd=ds,
                               env=env,stdout=log,stderr=subprocess.STDOUT)
        print(time.ctime(),stage,ds,seed,gpu,uid,p.pid,flush=True)
        active[p]=(gpu,ds,seed)
        jobs.remove(job)
    time.sleep(5)
assert len(list(Path('.').glob('*/*.verified')))==6
