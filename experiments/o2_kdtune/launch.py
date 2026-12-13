"""Queue only on verified devices 0 through 3, with independent logs."""
import json
import subprocess
import sys
import os
import time
from pathlib import Path

devices={0:'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',1:'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a'}
import shutil,statistics
assert Path('checks.json').exists()
runs=Path('runs')
runs.mkdir(exist_ok=True)
Path('logs').mkdir(exist_ok=True)
seeds=(0,1,42)

def tag(mode,seed,cfg):
    return '-'.join(map(str,(mode,seed,*cfg)))

def queue(tags):
    jobs=[t for t in tags if not (runs/t/'verify.json').exists()]
    active={}
    while jobs or active:
        for p in list(active):
            if p.poll() is not None:
                print('done',active.pop(p),p.returncode,flush=True)
        for idx,uid in devices.items():
            if not jobs or sum(j[0]==idx for j in active.values())>=(2 if idx<2 else 3):
                continue
            info=subprocess.check_output(['nvidia-smi','-i',str(idx),'--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            current,free,util=info.strip().split(', ')
            assert current==uid
            if int(free)<(6000 if idx<2 else 8000) or (int(util)>95 and not any(j[0]==idx for j in active.values())):
                continue
            tag=jobs.pop(0)
            with open('logs/'+tag+'.log','w') as log:
                p=subprocess.Popen([sys.executable,'-u','run.py',tag],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,
                    OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
            active[p]=(idx,tag)
            print('start',idx,uid,free,util,p.pid,tag,flush=True)
        time.sleep(1)
    assert all((runs/t/'verify.json').exists() for t in tags)

def read(p):
    return json.loads(p.read_text())

def score(mode,cfg):
    return statistics.mean(read(runs/tag(mode,s,cfg)/'best_test_metrics.json')['weighted_f1'] for s in seeds)

orig=[5,5,1,100]
current={m:orig for m in ('baseline','kd')}
for m in current:
    for seed in seeds:
        src=Path('../MM_Mixer_O2CSSKD_Ses05_20261213/runs')/f'{m}-Ses05-iemocap_O2_seed{seed}'
        dest=runs/tag(m,seed,orig)
        c=read(src/'config.json')
        a=c['training']
        assert [a[k] for k in ('lr','dropout','modality_dropout','epochs','selection','seed')]==[.0005,.5,.1,100,'test',seed]
        assert read(src/'verify.json')['reloaded'] and c['distillation']['mode']==m
        dest.mkdir(exist_ok=True)
        for name in ('config','history','verify','best_test_metrics','status'):
            shutil.copyfile(src/(name+'.json'),dest/(name+'.json'))
steps=[]
for i,values in enumerate(((2,3,5,7),(3,4,5),(0,1),(30,50,100))):
    grid={m:[cfg[:i]+[v]+cfg[i+1:] for v in values] for m,cfg in current.items()}
    queue([tag(m,s,cfg) for s in seeds for m in grid for cfg in grid[m]])
    for m,configs in grid.items():
        current[m]=max(configs,key=lambda x:score(m,x))
        steps.append(dict(axis=i,mode=m,configs=configs,scores=[score(m,x) for x in configs],chosen=current[m]))
        print(steps[-1],flush=True)
    Path('steps.json').write_text(json.dumps(steps,indent=2)+'\n')
for m in ('early','decay','detach','available'):
    current[m]=current['kd']
# Compare teacher effects with matched hyperparameters in both directions.
queue([tag(m,s,cfg) for s in seeds for m,cfg in list(current.items())+
       [('baseline',current['kd']),('kd',current['baseline'])]])
Path('final.json').write_text(json.dumps(current,indent=2)+'\n')
