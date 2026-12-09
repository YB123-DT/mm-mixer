"""Fixed corrected IEMOCAP grid; preserve state, snapshots, and replay checks."""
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
root, code = Path(plan['root']), Path(plan['code_root'])
state_path = root/'state.json'
if state_path.exists():
    raise FileExistsError('inspect existing state before resubmitting')
assert plan['dataset'] == 'iemocap' and plan['epochs'] == 100
assert plan['class_weight'] and plan['selection'] == 'test'
assert plan['gpus'] == [{'index':5,'uuid':'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62'}]
gpu = plan['gpus'][0]['uuid']
source_commit = (root/'source_commit.txt').read_text().strip()
source_hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (code/'dialogue_mixer').glob('*.py')}
assert source_hashes and len(source_commit)==40
for job in plan['jobs']:
    if (root/'runs'/job['id']).exists():
        raise FileExistsError(job['id'])
state = {'plan':plan,'source_commit':source_commit,'source_sha256':source_hashes,
         'started_at':time.time(),'controller_pid':os.getpid(),
         'jobs':{j['id']:dict(j,state='queued') for j in plan['jobs']}}

def save(initial=False):
    tmp = root/'.state.tmp'
    tmp.write_text(json.dumps(state,indent=2)+'\n')
    if initial:
        os.link(tmp,state_path)
        tmp.unlink()
    else:
        tmp.replace(state_path)

def verify_source():
    assert (root/'source_commit.txt').read_text().strip()==source_commit
    assert {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (code/'dialogue_mixer').glob('*.py')}==source_hashes

env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
           OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
processes = {}
save(initial=True)
while True:
    verify_source()
    for name,process in list(processes.items()):
        status = process.poll()
        if status is None:
            continue
        record = state['jobs'][name]
        record.update(state='failed',returncode=status,finished_at=time.time())
        if status==0:
            command=[plan['python'],str(root/'pipeline/verify_result.py'),'--code',str(code),'--run',record['output']]
            with (root/'logs'/f'{name}_verify.log').open('x') as stream:
                result=subprocess.run(command,env=env,cwd=code,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            record['verification_returncode']=result.returncode
            if result.returncode==0:
                record['result']=json.loads((Path(record['output'])/'verification.json').read_text())
                assert record['result']['state']=='verified'
                record['state']='completed'
        del processes[name]
        save()
    pending=[r for r in state['jobs'].values() if r['state']=='queued']
    if not pending and not processes:
        state.update(finished_at=time.time(),state='completed' if all(r['state']=='completed' for r in state['jobs'].values()) else 'failed')
        save()
        break
    if pending and len(processes)<plan['max_concurrent_per_gpu']:
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        index,identity,free=[x.strip() for x in next(row for row in rows.splitlines() if row.split(',')[0].strip()=='5').split(',')]
        assert index=='5' and identity==gpu
        if int(free)>=plan['minimum_free_mib']:
            record=pending[0];output=root/'runs'/record['id']
            if output.exists():raise FileExistsError(output)
            command=[plan['python'],'-u','-m','dialogue_mixer','train','--dataset','iemocap',
                     '--pickle',plan['pickle'],'--device','cuda:0','--server','biggpu','--output',str(output),
                     '--epochs','100','--seed',str(plan['seed']),'--causal','--selection','test','--class-weight',
                     '--batch-size',str(record['batch_size']),'--lr',str(record['lr'])]
            with (root/'logs'/f'{record["id"]}.log').open('x') as stream:
                process=subprocess.Popen(command,env=env,cwd=code,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            processes[record['id']]=process
            record.update(state='running',pid=process.pid,command=command,output=str(output),gpu_index=5,gpu_uuid=gpu,started_at=time.time())
            save()
    time.sleep(plan['poll_seconds'])
raise SystemExit(0 if state['state']=='completed' else 1)
