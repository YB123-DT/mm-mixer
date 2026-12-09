"""Fixed eight-run IEMOCAP batch/LR grid with a verified existing reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('--plan', required=True)
a = p.parse_args()
plan = json.loads(Path(a.plan).read_text())
root = Path(plan['root'])
state_path = root/'state.json'
if state_path.exists():
    raise FileExistsError('state exists; do not duplicate or overwrite experiments')
reference = Path(plan['reference']['run'])
verification = json.loads((reference/'verification.json').read_text())
assert verification['state'] == 'verified'
config = json.loads((reference/'config.json').read_text())
assert config['training']['batch_size'] == 8 and config['training']['lr'] == 1e-4
assert config['training']['epochs'] == plan['epochs'] and config['training']['seed'] == plan['seed']
assert config['selection'] == plan['selection']
for name, expected in config['source_sha256'].items():
    assert hashlib.sha256((Path(plan['code_root'])/'dialogue_mixer'/name).read_bytes()).hexdigest() == expected
state = {'plan': plan, 'started_at': time.time(), 'controller_pid': os.getpid(),
         'reference': verification, 'jobs': {job['id']: dict(job, state='queued') for job in plan['jobs']}}

def save():
    tmp = state_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2)+'\n')
    tmp.replace(state_path)

(root/'logs').mkdir(parents=True, exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan['gpu_uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
processes = {}
save()
while True:
    for job_id, process in list(processes.items()):
        code = process.poll()
        if code is None:
            continue
        record = state['jobs'][job_id]
        record.update(state='failed', returncode=code, finished_at=time.time())
        if code == 0:
            command = [plan['python'], str(root/'pipeline'/'verify_result.py'), '--code', plan['code_root'], '--run', record['output']]
            with (root/'logs'/f'{job_id}_verify.log').open('w') as log:
                v = subprocess.run(command, env=env, cwd=plan['code_root'], stdout=log, stderr=subprocess.STDOUT)
            record['verification_returncode'] = v.returncode
            if v.returncode == 0:
                record['state'] = 'completed'
                record['result'] = json.loads((Path(record['output'])/'verification.json').read_text())
        del processes[job_id]
        save()
    pending = [r for r in state['jobs'].values() if r['state'] == 'queued']
    if not pending and not processes:
        state['finished_at'] = time.time()
        state['state'] = 'completed' if all(r['state']=='completed' for r in state['jobs'].values()) else 'failed'
        save()
        break
    if pending and len(processes) < plan['concurrency']:
        rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        index, uuid, free = [x.strip() for x in next(line for line in rows.splitlines() if line.split(',')[0].strip()==str(plan['gpu_index'])).split(',')]
        assert index != '4' and uuid == plan['gpu_uuid']
        if int(free) >= 6000:
            record = pending[0]
            output = root/'runs'/record['id']
            if output.exists():
                raise FileExistsError(output)
            command = [plan['python'],'-u','-m','dialogue_mixer','train','--dataset',plan['dataset'],
                       '--pickle',plan['pickle'],'--device','cuda:0','--server','biggpu',
                       '--output',str(output),'--epochs',str(plan['epochs']),'--seed',str(plan['seed']),
                       '--causal','--selection','test','--batch-size',str(record['batch_size']),'--lr',str(record['lr'])]
            with (root/'logs'/f'{record["id"]}.log').open('w') as log:
                process = subprocess.Popen(command,env=env,cwd=plan['code_root'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            record.update(state='running',pid=process.pid,command=command,output=str(output),started_at=time.time())
            processes[record['id']] = process
            save()
    time.sleep(10)
raise SystemExit(0 if state['state']=='completed' else 1)
