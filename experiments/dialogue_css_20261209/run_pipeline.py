"""Two fixed single-seed jobs; no search, retries, or protocol changes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('--root', required=True)
args = parser.parse_args()
root = Path(args.root)
python = '/data2/yb/reproduction_envs/s0/bin/python'
gpu = 'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62'
state_path = root/'launch_state.json'
if state_path.exists():
    raise FileExistsError('launch state already exists; inspect before re-submitting')
state = {'source_commit': (root/'source_commit.txt').read_text().strip(),
         'server': 'biggpu', 'gpu_index': 5, 'gpu_uuid': gpu, 'controller_pid': os.getpid(),
         'started_at': time.time(), 'jobs': {}}

def save():
    temporary = state_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2)+'\n')
    temporary.replace(state_path)

env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
processes = {}
for dataset, epochs, pickle in [
    ('iemocap', 100, '/data2/yb/multimodalERC/IEMOCAP/external/CSS/data/iemocap_multimodal_features.pkl'),
    ('meld', 50, '/data2/yb/paper/CSS_official/data/meld_multimodal_features.pkl')]:
    output = root/'formal'/f'{dataset}_seed2025'
    if output.exists():
        raise FileExistsError(output)
    while True:
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
        row = next(line for line in rows.splitlines() if line.split(',')[0].strip() == '5')
        index, identity, free = [part.strip() for part in row.split(',')]
        assert index != '4' and identity == gpu
        if int(free) >= 6000:
            break
        time.sleep(30)
    command = [python, '-u', '-m', 'dialogue_mixer', 'train', '--dataset', dataset,
               '--pickle', pickle, '--device', 'cuda:0', '--server', 'biggpu',
               '--output', str(output), '--epochs', str(epochs), '--seed', '2025',
               '--causal', '--selection', 'test']
    log = root/'logs'/f'formal_{dataset}_seed2025.log'
    with log.open('w') as stream:
        p = subprocess.Popen(command, cwd=root/'code', env=env,
                             stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    processes[dataset] = p
    state['jobs'][dataset] = {'state': 'running', 'pid': p.pid, 'command': command,
                              'log': str(log), 'output': str(output), 'started_at': time.time()}
    save()
    time.sleep(10)
while processes:
    for dataset, process in list(processes.items()):
        code = process.poll()
        if code is None:
            continue
        record = state['jobs'][dataset]
        record.update(returncode=code, finished_at=time.time(), state='failed')
        if code == 0:
            command = [python, str(root/'pipeline'/'verify_result.py'), '--code', str(root/'code'), '--run', record['output']]
            with (root/'logs'/f'verify_{dataset}.log').open('w') as stream:
                verification = subprocess.run(command, cwd=root/'code', env=env, stdout=stream, stderr=subprocess.STDOUT)
            record['verification_returncode'] = verification.returncode
            if verification.returncode == 0:
                record['state'] = 'completed'
                record['result'] = json.loads((Path(record['output'])/'verification.json').read_text())
        del processes[dataset]
        save()
    if processes:
        time.sleep(30)
state['finished_at'] = time.time()
state['state'] = 'completed' if all(v['state'] == 'completed' for v in state['jobs'].values()) else 'failed'
save()
raise SystemExit(0 if state['state'] == 'completed' else 1)
