from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, subprocess, sys, time

def run(item,gpu):
    name,cmd=item
    path=Path(name)
    if cmd[0]=="student.py":
        while not Path(f"{cmd[1]}_{cmd[2]}.json").exists():
            time.sleep(5)
    if (path/'verified').exists():
        return
    assert not path.exists() and gpu in (3,5)
    while True:
        row=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        assert int(row[0])==gpu
        if int(row[2])>5500:
            break
        time.sleep(15)
    with open(name+'.log','w') as f:
        p=subprocess.Popen([sys.executable,*cmd],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=row[1]))
        print(time.ctime(),p.pid,row,cmd,flush=True)
        assert p.wait()==0 and (path/'verified').exists(),name
        print(time.ctime(),name,'verified',flush=True)

phase=sys.argv[1]
if phase=='teacher':
    jobs=[(f'{ds}_{v}_ce{s}',['specialist.py',ds,v,str(s)]) for ds in ('iemocap','f4','f1','meld') for v in ('ta','av') for s in (0,1)]
else:
    assert phase=='student'
    jobs=[(f'{ds}_{mode}_{s}',['student.py',ds,mode,str(s)]) for ds in ('iemocap','f4','f1','meldA','meldB') for s in (0,1,42) for mode in ('full','mass')]
def lane(gpu):
    with ThreadPoolExecutor(3) as pool:
        tasks=[]
        for item in jobs[int(gpu==5)::2]:
            tasks.append(pool.submit(run,item,gpu))
            time.sleep(2)
        for task in tasks:
            task.result()
with ThreadPoolExecutor(2) as pool:
    list(pool.map(lane,[3,5]))
Path(phase+'_complete').touch()
