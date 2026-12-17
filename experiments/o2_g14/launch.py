import os,subprocess,time,sys
from pathlib import Path
root=Path.cwd()
gpus={0:'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',1:'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',5:'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62'}
def free(g):
    uuid,mem=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    assert uuid==gpus[g]
    return int(mem)
jobs=[(ds,m,s) for m in ['G1','G2','G4','G3'] for s in [0,1,42] for ds in ['iemocap','meld','f4']]
active={}
while jobs or active:
    for p,k in list(active.items()):
        if p.poll() is not None:
            print('exit',p.returncode,k,flush=True)
            del active[p]
    for g,limit in [(2,5),(0,2),(1,2),(5,3)]:
        if not jobs:break
        if list(active.values()).count(g)>=limit or free(g)<3500:continue
        ds,m,s=jobs.pop(0)
        d=root/f'{ds}_{m}_{s}'
        if d.exists():continue
        d.mkdir()
        if ds!='f4':
            for item in ['base','code',ds+'.json',ds+'.pt']:(d/item).symlink_to(root/ds/item)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus[g],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=f'{root}/{ds}:{root}/{ds}/code')
        with (d/'log').open('w') as f:
            p=subprocess.Popen([sys.executable,'-u',str(root/'train.py'),ds,m,str(s)],env=env,cwd=d,stdout=f,stderr=subprocess.STDOUT)
        active[p]=g
        print(d.name,p.pid,g,flush=True)
    if any((root/k/'log').exists() and 'Traceback' in (root/k/'log').read_text() for k in [f'{a}_G1_0' for a in ['iemocap','meld','f4']]):break
    time.sleep(4)
