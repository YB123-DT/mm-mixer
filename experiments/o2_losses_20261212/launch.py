"""Run from frozen code/ on biggpu using the original O2 training configs."""
import json
from pathlib import Path
import subprocess
import os
import sys
import time

root=Path.cwd().parent
cards={2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a',
       5:'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62',6:'GPU-e4cafb17-818e-216a-b94a-7440063a9153'}
running=[]
def refresh():
    for p,gpu,name in running[:]:
        if p.poll() is not None:
            running.remove((p,gpu,name))
            assert p.returncode==0 and (root/'runs'/name/'verified.json').exists(),name


def execute(ds,variant,seed):
    name=f'{ds}_{variant}_{seed}'
    if (root/'runs'/name/'verified.json').exists():
        return
    while True:
        refresh()
        slots=[]
        for gpu,uuid in cards.items():
            uid,free=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
            assert uid==uuid
            jobs=sum(gpu==g for _,g,_ in running)
            if jobs<3 and int(free)>11000:
                slots.append((jobs,-int(free),gpu))
        if slots:
            break
        time.sleep(6)
    gpu=min(slots)[-1]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[gpu],CUDA_DEVICE_ORDER='PCI_BUS_ID',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cmd=[sys.executable,str(Path(__file__).with_name('train.py')),ds,variant,str(seed)]
    with (root/(name+'.log')).open('x') as log:
        p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    running.append((p,gpu,name))
    print(json.dumps(dict(name=name,pid=p.pid,gpu=gpu,uuid=cards[gpu],cmd=cmd)),flush=True)
    time.sleep(2)


groups = [("DARTS","LA25","LA50","LA75")] if os.environ.get("O2_TRAJECTORY") == "1" else [("CE","LA25","LA50","LA75"),("DARTS",)]
for variants in groups:
    for seed in (0,1,42):
        for variant in variants:
            for ds in ('iemocap','meld'):
                execute(ds,variant,seed)
    while running:
        refresh()
        time.sleep(3)
