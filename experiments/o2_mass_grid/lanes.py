import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

def run(args):
    ds,mode,seed,gpu=args
    d=Path(f'{ds}_{mode}_{seed}')
    if (d/'verified').exists():
        return
    assert not d.exists(), d
    while True:
        table=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        row=next(x.split(', ') for x in table.splitlines() if x.split(', ')[0]==str(gpu))
        assert gpu in (3,5)
        if int(row[2])>=5500:
            break
        time.sleep(20)
    script=['factor.py'] if ds=='f4' else ['css.py','student']
    command=[sys.executable,'preflight.py',*script,ds,mode,str(seed)]
    print(time.ctime(),row,command,flush=True)
    with open(str(d)+'.log','w') as log:
        subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=row[1]),stdout=log,stderr=subprocess.STDOUT,check=True)
    assert (d/'verified').exists()
    print(time.ctime(),d,'verified',flush=True)

cases=[(ds,'mass'+str(i),s,3 if (s+dsid+i)%2 else 5)
       for i in (3,1,2,4) for s in (0,1,42) for dsid,ds in enumerate(('f4','iemocap','meld'))]
def lane(gpu):
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[r for r in cases if r[-1]==gpu]))
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(lane,[3,5]))
Path('complete').touch()
