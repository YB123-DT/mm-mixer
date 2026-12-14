"""Schedule training, cache replay and verification on biggpu."""
import os
from pathlib import Path
import subprocess
import sys
import time

seeds = (0,1,42)
queue = [(ds,w,'teacher',s) for ds in ('iemocap','meld') for w in ('1','2','all') for s in seeds]
active = {}
done = set()
failed = []
while active or queue:
    for proc,(gpu,job) in list(active.items()):
        if proc.poll() is None:
            continue
        del active[proc]
        ds,w,stage,s = job
        print(time.ctime(),job,proc.returncode,flush=True)
        if proc.returncode:
            failed.append(job)
            continue
        done.add(job)
        if stage=='teacher' and all((ds,w,stage,i) in done for i in seeds):
            queue.insert(0,(ds,w,'cache',0))
        if stage=='cache':
            queue[0:0]=[(ds,w,'train',i) for i in seeds]
        if stage=='train':
            queue.insert(0,(ds,w,'verify',s))
    for gpu in (None,None,3,2,0,1):
        if sum(dev==gpu for dev,_ in active.values())>=2:
            continue
        job=next((j for j in queue if (j[2] in ('cache','verify'))==(gpu is None)),None)
        if not job:
            continue
        ds,w,stage,s=job
        if ds=='meld' and not Path('meld_checked').exists():
            continue
        uid=''
        if gpu is not None:
            uid,mem,util=subprocess.check_output(['nvidia-smi','-i',str(gpu),
                '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            if int(mem)<5000 or int(util)>90:
                continue
        path=Path(f'{ds}_{w}')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,PYTHONPATH=str((path/'code').absolute()),
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with (path/f'{stage}_{s}.log').open('x') as log:
            proc=subprocess.Popen([sys.executable,'../run.py',ds,w,stage,str(s)],cwd=path,
                                  env=env,stdout=log,stderr=subprocess.STDOUT)
        active[proc]=(gpu,job)
        queue.remove(job)
        print(time.ctime(),job,proc.pid,gpu,uid,flush=True)
    time.sleep(5)
assert not failed and len(done)==60,failed
