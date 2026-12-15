"""Run only prepared jobs, checking host capacity before every launch."""
import os
from pathlib import Path
import subprocess
import sys
import time

fixed = sys.argv[1:] == ["fixed"]
queue=[(f'{ds}_{m}_{s}','train') for ds in ('iemocap','meld') for s in (0,1,42) for m in ('E1','E2','E3')]
if fixed:
    queue = [(f'iemocap_{m}_{s}','train') for s in (0,1,42) for m in ('E4','E5')]
script = 'fixed.py' if fixed else 'study.py'
if sys.argv[1:] in (['conditional'], ['conditional-f4']):
    script = 'conditional.py'
    queue = [(f'{ds}_{m}_{s}','train') for s in (0,1,42)
             for m in ('all','gate','random') for ds in ('f4','iemocap')]
if sys.argv[1:] == ['conditional-f4']:
    queue = [job for job in queue if job[0].startswith('f4_')]
if sys.argv[1:] == ['strength']:
    script = 'strength.py'
    queue = [(f'{ds}_{m}_{s}','train') for s in (0,1,42)
             for m in ('half','double','quad','unit') for ds in ('f4','iemocap')]
if sys.argv[1:] == ["shuffle"]:
    script = "conditional.py"
    queue = [(f"{ds}_{m}_{s}", "train") for s in (0,1,42)
             for ds,m in (("f4","K4"),("f4","K5"),("f4","K6"),("iemocap","K6"))]
if sys.argv[1:] == ["matched"]:
    script = "conditional.py"
    queue = [(f"{ds}_K7_{s}", "train") for s in (0,1,42) for ds in ("f4","iemocap")]
if sys.argv[1:] == ["competition"]:
    script = "competition.py"
    queue = [(f"{ds}_{m}_{s}", "train") for s in (0,1,42) for m in ("repeat","change","release") for ds in ("f4","iemocap")]
if sys.argv[1:] == ["views"]:
    script = "competition.py"
    queue = [(f"{ds}_{m}_{s}", "train") for s in (0,1,42)
             for m in ("twice","pairmean","mixture") for ds in ("f4","iemocap")]
if sys.argv[1:] == ["hard"]:
    script = "competition.py"
    queue = [(f"{ds}_{m}_{s}", "train") for s in (0,1,42)
             for m in ("uniform","errors","boundary") for ds in ("f4","iemocap")]
if sys.argv[1:] == ["replace"]:
    script = "competition.py"
    queue = [(f"{ds}_replace_{s}", "train") for s in (0,1,42) for ds in ("f4","iemocap")]
if sys.argv[1:] == ["joint"]:
    script = "competition.py"
    queue = [(f"{ds}_{m}_{s}", "train") for s in (0,1,42)
             for m in ("agree","stop") for ds in ("f4","iemocap")]
slots = (None,None,2,0,1,3,5,7)
if sys.argv[1:2] in (["support"], ["support-iemocap"], ["support-three"]):
    datasets = ("iemocap",) if sys.argv[1] == "support-iemocap" else ("f4","iemocap")
    if sys.argv[1] == "support-three":
        datasets = ("f4","iemocap","meld")
    requested = tuple(map(int,os.environ.get('SUPPORT_GPUS','2,0,1,3,5,7').split(',')))
    assert requested and set(requested) <= {0,1,2,3,5,6,7} and len(set(requested)) == len(requested)
    slots = (None,None,*requested)
    script = "conditional.py"
    modes = sys.argv[2:]
    assert modes and all(m.isalnum() and m != 'mean' for m in modes)
    assert len(set(modes)) == len(modes) and Path("prep_done").is_file()
    queue = [(f"{ds}_{m}_{s}", "train") for s in (0,1,42) for m in modes for ds in datasets]
submitted = [d for d,_ in queue]
queue = [job for job in queue if not Path(job[0],"verified").exists()]
expected = len(submitted)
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
        elif stage=='train' and not d.startswith('f4_'):
            queue.insert(0,(d,'verify'))
        else:
            Path(d,'verified').touch()
    for gpu in slots:
        if sum(v[0]==gpu for v in active.values())>=2:
            continue
        job=next((j for j in queue if (j[1]=='verify')==(gpu is None) and Path(j[0],'ready').exists()),None)
        if not job:
            continue
        d,stage=job
        uid=''
        if gpu is not None:
            uid,mem,util=subprocess.check_output(['nvidia-smi','-i',str(gpu),
                '--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            if int(mem)<5000 or int(util)>92:
                continue
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,PYTHONPATH=str(Path(d,'code').absolute()),
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with Path(d,stage+'.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'../'+script,*d.split('_'),stage],cwd=d,
                               env=env,stdout=log,stderr=subprocess.STDOUT)
        active[p]=(gpu,d,stage)
        queue.remove(job)
        print(time.ctime(),d,stage,gpu,uid,p.pid,flush=True)
    if Path('prep_done').exists():
        for job in queue.copy():
            if not Path(job[0],'ready').exists():
                failed.append(job)
                queue.remove(job)
    time.sleep(5)
assert not failed and sum(Path(d,'verified').exists() for d in submitted)==expected,failed
