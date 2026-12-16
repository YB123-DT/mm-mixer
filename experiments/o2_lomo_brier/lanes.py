from concurrent.futures import ThreadPoolExecutor
import os, subprocess, sys, time
from pathlib import Path

def launch(case):
    ds,view,gpu=case
    path=Path(f'{ds}_{view}')
    if (path/'verified.json').exists():
        return
    assert not path.exists() and gpu in (3,5)
    while True:
        row=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        assert int(row[0])==gpu
        if int(row[2])>5500:
            break
        time.sleep(15)
    with open(str(path)+'.log','w') as f:
        cmd=[sys.executable,'teacher.py',ds.removeprefix('show_'),view]
        if ds.startswith('show_'):
            cmd.append('show')
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=row[1]))
        print(time.ctime(),p.pid,row,cmd,flush=True)
        assert p.wait()==0 and (path/'verified.json').exists(), path
        print(time.ctime(),path,'verified',flush=True)

def lane(gpu):
    with ThreadPoolExecutor(3) as pool:
        jobs=[]
        for j,ds in enumerate(('f4','f1','meldA','meldB','iemocap','show_f4','show_f1')):
            for i,v in enumerate(('tav','tv','ta','av')):
                if (i+j)%2==int(gpu==5):
                    jobs.append(pool.submit(launch,(ds,v,gpu)))
                    time.sleep(3)
        for job in jobs:
            job.result()
with ThreadPoolExecutor(2) as pool:
    list(pool.map(lane,[3,5]))
Path('complete').touch()
