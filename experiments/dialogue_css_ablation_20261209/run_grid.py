"""Run eight fixed Run A ablations once, then replay and summarize."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HEALTHY = {0: 'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',
           1: 'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',
           2: 'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4'}
FLAGS = {'no_l': 'temporal_axis', 'no_speaker': 'speaker_decoupling',
         'static_m': 'dynamic_modality', 'no_aux_entropy': 'auxiliary_entropy'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())
    root, code = Path(plan['root']), Path(plan['code_root'])
    verifier = root/'pipeline/verify_result.py'
    state_path = root/'state.json'
    if state_path.exists():
        raise FileExistsError('inspect existing state; never duplicate this queue')
    assert plan['server'] == 'biggpu' and plan['selection'] == 'test' and not plan['class_weight']
    assert {g['index']: g['uuid'] for g in plan['gpus']} == HEALTHY
    limits = {g['index']: g['max_concurrent'] for g in plan['gpus']}
    assert limits == {0: 4, 1: 2, 2: 2} and plan['minimum_free_mib'] >= 6000
    assert plan['separate_auxiliary_mask'] and plan['auxiliary_context'] == 'projection'
    assert 5 <= plan['poll_seconds'] <= 10
    expected = {(d, v) for d in ('iemocap', 'meld') for v in FLAGS}
    assert {(j['dataset'], j['variant']) for j in plan['jobs']} == expected and len(plan['jobs']) == 8
    for job in plan['jobs']:
        assert job['id'] == f"{job['dataset']}_{job['variant']}"
        assert job['ablation_flag'] == FLAGS[job['variant']]
        assert all(job[flag] == (flag != job['ablation_flag']) for flag in FLAGS.values())
        assert (job['batch_size'], job['lr'], job['epochs']) == (
            (32, 3e-4, 100) if job['dataset'] == 'iemocap' else (8, 1e-4, 50))
        assert job['gpu_index'] == (0 if job['dataset'] == 'iemocap' else
                                    1 + list(FLAGS).index(job['variant']) % 2)
        for path in (root/'runs'/job['id'], root/'logs'/f"{job['id']}.log",
                     root/'logs'/f"{job['id']}_verify.log"):
            if path.exists():
                raise FileExistsError(path)
        assert Path(job['pickle']).is_file()
    commit = (root/'source_commit.txt').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}', commit)
    files = [*(code/'dialogue_mixer').glob('*.py'), verifier, plan_path, Path(__file__)]
    assert files and verifier.is_file()

    def hashes():
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    frozen = hashes()
    state = dict(state='running', plan=plan, source_commit=commit, source_sha256=frozen,
                 controller_pid=os.getpid(), started_at=time.time(),
                 jobs={j['id']: dict(j, state='queued') for j in plan['jobs']})
    processes = {}

    def save(initial=False):
        temporary = root/f'.state.{os.getpid()}.tmp'
        with temporary.open('w') as stream:
            json.dump(state, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if initial:
            os.link(temporary, state_path)
            temporary.unlink()
        else:
            temporary.replace(state_path)

    def launch(command, environment, logfile):
        with logfile.open('x') as stream:
            return subprocess.Popen(command, cwd=code, env=dict(os.environ, **environment),
                                    stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)

    save(initial=True)
    try:
        while True:
            assert hashes() == frozen and (root/'source_commit.txt').read_text().strip() == commit
            for name, process in list(processes.items()):
                status = process.poll()
                if status is None:
                    continue
                record = state['jobs'][name]
                if record['state'] == 'running' and status == 0:
                    command = [plan['python'], str(verifier), '--code', str(code), '--run', record['output']]
                    record.update(state='verifying', returncode=status, training_finished_at=time.time(),
                                  verification_command=command)
                    child = launch(command, record['environment'], root/'logs'/f'{name}_verify.log')
                    record['verification_pid'] = child.pid
                    processes[name] = child
                    save()
                    continue
                was_verifying = record['state'] == 'verifying'
                record.update(state='failed', finished_at=time.time())
                record['verification_returncode' if was_verifying else 'returncode'] = status
                if was_verifying and status == 0:
                    output = Path(record['output'])
                    result = json.loads((output/'verification.json').read_text())
                    config = json.loads((output/'config.json').read_text())
                    assert result['state'] == 'verified' and result['epochs'] == record['epochs']
                    assert not config['training']['class_weight'] and config['class_weights'] is None
                    assert config['model']['separate_auxiliary_mask']
                    assert config['model']['auxiliary_context'] == 'projection'
                    assert all(config['model'][flag] == record[flag] for flag in FLAGS.values())
                    record.update(state='completed', result=result)
                del processes[name]
                save()
            pending = [j for j in state['jobs'].values() if j['state'] == 'queued']
            if not pending and not processes:
                state.update(state='completed' if all(j['state'] == 'completed' for j in state['jobs'].values()) else 'failed',
                             finished_at=time.time())
                save()
                summary = dict(state=state['state'], source_commit=commit, seed=plan['seed'], jobs=[])
                for record in state['jobs'].values():
                    output = Path(record['output'])
                    row = {k: record[k] for k in ('id', 'dataset', 'variant', 'state', 'batch_size', 'lr', 'epochs')}
                    if record['state'] == 'completed':
                        row.update(config=json.loads((output/'config.json').read_text()),
                                   **record['result']['selected'])
                    summary['jobs'].append(row)
                (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
                return 0 if state['state'] == 'completed' else 1
            if pending:
                rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                                '--format=csv,noheader,nounits'], text=True)
                devices = {int(i): (u.strip(), int(f)) for i, u, f in
                           (line.split(',') for line in rows.splitlines())}
                assert all(devices[i][0] == uuid for i, uuid in HEALTHY.items())
                rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                                '--format=csv,noheader,nounits'], text=True)
                active = {uuid: set() for uuid in HEALTHY.values()}
                for line in rows.splitlines():
                    uuid, pid = [part.strip() for part in line.split(',')]
                    if uuid in active:
                        active[uuid].add(pid)
                for record in pending:
                    index = record['gpu_index']
                    uuid, free = devices[index]
                    own = {str(p.pid) for n, p in processes.items() if state['jobs'][n]['gpu_index'] == index}
                    if len(own | active[uuid]) >= limits[index] or free < plan['minimum_free_mib']:
                        continue
                    output = root/'runs'/record['id']
                    if output.exists():
                        raise FileExistsError(output)
                    command = [plan['python'], '-u', '-m', 'dialogue_mixer', 'train', '--dataset', record['dataset'],
                               '--pickle', record['pickle'], '--output', str(output), '--device', 'cuda:0',
                               '--server', 'biggpu', '--epochs', str(record['epochs']), '--batch-size', str(record['batch_size']),
                               '--lr', str(record['lr']), '--seed', str(plan['seed']), '--dim', str(plan['dim']),
                               '--layers', str(plan['layers']), '--causal', '--selection', 'test', '--no-class-weight',
                               '--separate-auxiliary-mask', '--auxiliary-context', 'projection',
                               '--no-' + record['ablation_flag'].replace('_', '-')]
                    environment = dict(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                    process = launch(command, environment, root/'logs'/f"{record['id']}.log")
                    record.update(state='running', pid=process.pid, command=command, environment=environment,
                                  output=str(output), gpu_uuid=uuid, free_mib_before_launch=free, started_at=time.time())
                    processes[record['id']] = process
                    save()
                    break
            time.sleep(plan['poll_seconds'])
    except BaseException as error:
        state.update(state='controller_stopped', error=repr(error), controller_stopped_at=time.time())
        save()
        raise


if __name__ == '__main__':
    raise SystemExit(main())
