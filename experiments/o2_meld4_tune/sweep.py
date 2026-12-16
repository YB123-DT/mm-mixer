from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, time, sys, os, subprocess

def fit(config,gpu):
    lr,drop,alpha,t,seed=config
    name=f'lr{lr:g}_d{drop:g}_a{alpha:g}_t{t:g}_s{seed}'
    path=Path(name)
    if not (path/'dev.json').exists():
        assert not path.exists() and gpu in (3,5)
        while True:
            row=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            assert int(row[0])==gpu
            if int(row[2])>5500:
                break
            time.sleep(15)
        with open(name+'.log','w') as f:
            cmd=[sys.executable,'fit.py',name,*map(str,config)]
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=row[1]))
            print(time.ctime(),p.pid,row,cmd,flush=True)
            assert p.wait()==0,name
    r=json.loads((path/'dev.json').read_text())
    assert config==tuple(r[k] for k in ('lr','dropout','alpha','T','seed'))
    print(name,r['epoch'],r['wf1'],flush=True)
    return r

def stage(jobs,name):
    def lane(gpu):
        with ThreadPoolExecutor(3) as pool:
            tasks=[]
            for item in jobs[int(gpu==5)::2]:
                tasks.append(pool.submit(fit,item,gpu))
                time.sleep(2)
            return [t.result() for t in tasks]
    with ThreadPoolExecutor(2) as pool:
        out=sorted(sum(pool.map(lane,[3,5]),[]),key=lambda x:-x['wf1'])
    Path(name+'.json').write_text(json.dumps(out,indent=2))
    print(name,out[0],flush=True)
    return out[0]

baseline=(6.25e-5,.4,1.,1.)
a=stage([(*baseline,0)]+[(lr,d,1.,1.,0) for lr in (2e-5,4e-5,8e-5,1e-4) for d in (.3,.4,.5)],'grid')
b=stage([(a['lr'],a['dropout'],alpha,t,0) for alpha in (1.,.9,.8,.7) for t in (1.,.75,1.25)],'kd')
chosen=tuple(b[k] for k in ('lr','dropout','alpha','T'))
stage([(*cfg,s) for cfg in dict.fromkeys([baseline,chosen]) for s in (0,1,42)],'confirm')
