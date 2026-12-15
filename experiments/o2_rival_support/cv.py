"""Run a bounded set of internal-validation jobs on archived biggpu inputs."""
from pathlib import Path
import os
import json
import sys
import subprocess
import time
import csv
import statistics
import torch
from targets import HUMAN,construct
from hashlib import sha256

SLOTS=tuple(map(int, os.environ.get('SUPPORT_GPUS','7,2,3,0,1').split(',')))
assert SLOTS and set(SLOTS) <= {0,1,2,3,5,6,7} and len(set(SLOTS)) == len(SLOTS)
SEEDS=(0,1,42)


def inventory():
    result={}
    for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
                                         '--format=csv,noheader,nounits'],text=True).splitlines():
        n,uuid,free,util=line.split(', ')
        if int(n) in SLOTS:
            result[int(n)]=(uuid,int(free),int(util))
    assert 4 not in result and len(set(x[0] for x in result.values()))==len(SLOTS)
    return result


def schedule(jobs,folder,script):
    running={}
    failed=[]
    while jobs or running:
        for proc,(gpu,key,handle) in list(running.items()):
            if proc.poll() is None:
                continue
            handle.close()
            del running[proc]
            print(time.ctime(),'exit',key,proc.returncode,flush=True)
            if proc.returncode or not (folder/key/'verified.json').is_file():
                failed.append(key)
        if not failed:
            for gpu in SLOTS:
                if not jobs:
                    break
                if sum(j[0]==gpu for j in running.values())>=2:
                    continue
                uuid,mem,util=inventory()[gpu]
                if mem<5500 or util>92:
                    continue
                key,args=jobs.pop(0)
                handle=(folder/(key+'.log')).open('x')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
                proc=subprocess.Popen([sys.executable,script,*args],env=env,stdout=handle,stderr=subprocess.STDOUT)
                running[proc]=(gpu,key,handle)
                print(time.ctime(),'start',key,gpu,uuid,proc.pid,flush=True)
        if failed and not running:
            break
        time.sleep(4)
    assert not failed,failed


def summarize(folder,keys):
    rows=[json.loads((folder/k/'verified.json').read_text()) for k in keys]
    with (folder/'runs.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for mode in sorted(set(r['mode'] for r in rows)):
        scores=[r['wf1'] for r in rows if r['mode']==mode]
        print(mode,len(scores),round(statistics.mean(scores),4),flush=True)


def run(folder,modes,seeds,recipe=construct):
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True)
    for fold in range(1,5):
        b=torch.load(f'cv{fold}.bundle',weights_only=False)
        for mode in modes:
            t,meta=recipe(b,mode)
            path=folder/f'cv{fold}_{mode}.pt'
            if path.exists():
                assert torch.equal(torch.load(path,weights_only=True),t)
            else:
                torch.save(t,path)
            meta['sha256']=sha256(path.read_bytes()).hexdigest()
            path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    jobs=[]
    keys=[]
    for s in seeds:
        for fold in range(1,5):
            for mode in modes:
                key=f'cv{fold}_{mode}_{s}'
                keys.append(key)
                if not (folder/key/'verified.json').exists():
                    jobs.append((key,['fit',str(fold),mode,str(s),str(folder)]))
    schedule(jobs,folder,'folds.py')
    summarize(folder,keys)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[3:] or HUMAN,tuple(map(int,sys.argv[2].split(','))))
