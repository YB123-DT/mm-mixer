import os,sys,subprocess as sp,time
from pathlib import Path
pool={3:4,5:3,2:1}
tasks=[(ds,m,str(s)) for ds in ('iemocap','meld') for s in (0,1,42) for m in ('no_m','no_l','no_d','fixed_gate')]
active={}
while tasks or active:
    for proc in list(active):
        if proc.poll() is not None:
            print('done',active.pop(proc),proc.returncode,flush=True)
            if proc.returncode:tasks.clear()
    for gpu,n in pool.items():
        if not tasks or list(active.values()).count(gpu)>=n:continue
        uuid,free=sp.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        if int(free)<4800:continue
        task=tasks.pop(0)
        with open('_'.join(task)+'.log','x') as f:
            p=sp.Popen([sys.executable,'-u','student.py',*task],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),stdout=f,stderr=sp.STDOUT)
        active[p]=gpu
        print(task,gpu,uuid,free,p.pid,flush=True)
    time.sleep(2)
assert len(list(Path('.').glob('*/verified')))==24
