"""Run only prepared jobs, checking host capacity before every launch."""
import os
from pathlib import Path
import subprocess
import sys
import time

queue=[(f'{ds}_{m}_{s}','train') for ds in ('iemocap','meld') for s in (0,1,42) for m in ('pool','mass','partial')]
active={}
failed=[]
while queue or active:
    for proc,(gpu,d,stage) in list(active.items()):
        if proc.poll() is None:
            continue
        del active[proc]
        print(time.ctime(),d,stage,proc.returncode,flush=True)
        if proc.returncode:
            failed.append((d,stage))
        elif stage=='train':
            queue.insert(0,(d,'verify'))
        else:
            Path(d,'verified').touch()
    for gpu in (None,None,2,0,1,3):
        if sum(v[0]==gpu for v in active.values())>=2:
            continue
        job=next((j for j in queue if (j[1]=='verify')==(gpu is None) and Path(j[0].rsplit('_',1)[0],'ready').exists()),None)
        if not job:
            continue
        d,stage=job
        uid=''
        if gpu is not None:
            uid,mem,util=subprocess.check_output(['nvidia-smi','-i',str(gpu),
                '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            if int(mem)<5000 or int(util)>92:
                continue
        if stage=='train':
            src=Path(d.rsplit('_',1)[0])
            ds=d.split('_')[0]
            (Path(d)/'runs').mkdir(parents=True)
            for f in ('base','code','source_commit.txt',ds+'.pt',ds+'.json'):
                (Path(d)/f).symlink_to((src/f).resolve())
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,PYTHONPATH=str(Path(d,'code').absolute()),
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with Path(d,stage+'.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'../rival.py',*d.split('_'),stage],cwd=d,
                               env=env,stdout=log,stderr=subprocess.STDOUT)
        active[p]=(gpu,d,stage)
        queue.remove(job)
        print(time.ctime(),d,stage,gpu,uid,p.pid,flush=True)
    if Path('prep_done').exists():
        for job in queue.copy():
            if not Path(job[0].rsplit('_',1)[0],'ready').exists():
                failed.append(job)
                queue.remove(job)
    time.sleep(5)
assert not failed and len(list(Path('.').glob('*/verified')))==18,failed
