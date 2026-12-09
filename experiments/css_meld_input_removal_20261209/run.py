"""Persistent one-shot author CSS MELD input-removal evaluation."""
import json
import os
from pathlib import Path
import subprocess
import time

root = Path('/data2/yb/multimodalERC/MM_Mixer_CSS_InputRemoval_20261209')
state_path = root/'status.json'
if state_path.exists():
    raise FileExistsError(state_path)
command = ['/data2/yb/reproduction_envs/s0/bin/python','-u',str(root/'evaluate_inputs.py'),
           '--source',str(root/'source'),'--checkpoint',str(root/'author_weights/meld.pt'),
           '--pickle','/data2/yb/paper/CSS_official/data/meld_multimodal_features.pkl',
           '--output',str(root/'meld.json')]
environment = dict(CUDA_VISIBLE_DEVICES='GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e',
                   CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
state = dict(state='running',command=command,environment=environment,physical_gpu=7,server='biggpu',started_at=time.time(),controller_pid=os.getpid())
with (root/'inference.log').open('x') as stream:
    process = subprocess.Popen(command,env=dict(os.environ,**environment),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    state['pid']=process.pid
    state_path.write_text(json.dumps(state,indent=2)+'\n')
    state['returncode']=process.wait()
state.update(finished_at=time.time(),state='completed' if state['returncode']==0 and (root/'meld.json').is_file() else 'failed')
state_path.write_text(json.dumps(state,indent=2)+'\n')
raise SystemExit(state['returncode'])
