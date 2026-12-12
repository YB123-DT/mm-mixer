"""Run from frozen code/ on biggpu using the original O2 training configs."""
import json
from pathlib import Path
import subprocess
import os
import sys
import time

root=Path.cwd().parent
ref=root.parent/'MM_Mixer_DialogueCSS_BlockOrder_20261211'/'runs'
cards={2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a',
       5:'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62',6:'GPU-e4cafb17-818e-216a-b94a-7440063a9153'}
active=[]
def launch(stage,seed,gpu):
    name=f'{stage}_{seed}'
    out=root/'runs'/name
    assert not out.exists()
    cfg=json.loads((ref/f'iemocap_O2_seed{seed}'/'config.json').read_text())['training']
    cfg.update(output=str(out),m_stage=stage)
    cmd=[sys.executable,'-m','dialogue_mixer.train','train']
    for k,v in cfg.items():
        if k=='action' or v is None:
            continue
        flag=k.replace('_','-')
        if isinstance(v,bool):
            cmd.append(('--' if v else '--no-')+flag)
        else:
            cmd.extend(['--'+flag,str(v)])
    verify=[sys.executable,'experiments/dialogue_css_block_order_20261211/verify_result.py',
            '--code',str(Path.cwd()),'--run',str(out)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[gpu],CUDA_DEVICE_ORDER='PCI_BUS_ID',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (root/(name+'.log')).open('x') as log:
        p=subprocess.Popen(['bash','-c','"$@" && '+__import__('shlex').join(verify),'bash',*cmd],
                           env=env,stdout=log,stderr=subprocess.STDOUT)
    active.append((name,p))
    print(json.dumps(dict(name=name,pid=p.pid,gpu=gpu,uuid=cards[gpu],cmd=cmd,verify=verify)),flush=True)

for j in range(9):
    gpu=list(cards)[j%4]
    while True:
        line=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uid,free=line.strip().split(',')
        assert uid==cards[gpu]
        assert all(p.poll() in (None,0) for _,p in active)
        if int(free)>11000:
            break
        time.sleep(15)
    launch('S'+str(j%3+1),(0,1,42)[j//3],gpu)
    time.sleep(2 if j!=3 else 4)
for name,p in active:
    print(name,p.wait(),flush=True)
