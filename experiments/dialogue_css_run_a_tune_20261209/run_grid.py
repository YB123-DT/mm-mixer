"""Two-stage Run A tuning with fixed budgets, isolated runs and exact replay."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import time

HEALTHY = {0: 'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',
           1: 'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',
           2: 'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',
           3: 'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a'}
TERMINAL = {'completed', 'failed', 'reused'}


def base_job(plan, dataset):
    return dict(dataset=dataset, seed=plan['seed'], **plan['datasets'][dataset])


def make_capacity_jobs(plan, dataset):
    jobs = []
    for index, (dim, layers, dropout) in enumerate(product(
            plan['capacity_grid']['dim'], plan['capacity_grid']['layers'], plan['capacity_grid']['dropout'])):
        name = f'{dataset}_cap_d{dim}_l{layers}_p{int(dropout*100):02d}'
        jobs.append(dict(base_job(plan,dataset), id=name, stage='capacity', capacity_index=index,
                         dim=dim, layers=layers, dropout=dropout, auxiliary_weight=.3,
                         modality_dropout=.1, state='queued'))
    return jobs


def select_capacity_winner(records):
    if len(records) != 12 or any(r['state'] != 'completed' for r in records):
        raise ValueError('all twelve capacity runs must be verified before selection')
    return max(records, key=lambda r: (r['result']['selected']['weighted_f1'], -r['capacity_index']))


def make_auxiliary_jobs(plan, dataset, winner):
    jobs = []
    for auxiliary_weight, modality_dropout in product(
            plan['auxiliary_grid']['auxiliary_weight'], plan['auxiliary_grid']['modality_dropout']):
        name = f'{dataset}_aux_a{int(auxiliary_weight*100):02d}_m{int(modality_dropout*100):02d}'
        record = dict(base_job(plan,dataset), id=name, stage='auxiliary',
                      **{k:winner[k] for k in ('dim','layers','dropout')},
                      auxiliary_weight=auxiliary_weight, modality_dropout=modality_dropout, state='queued')
        if auxiliary_weight == .3 and modality_dropout == .1:
            record.update(state='reused', reused_from=winner['id'], output=winner['output'], result=winner['result'])
        jobs.append(record)
    return jobs


def advance_phases(state):
    for dataset, phase in list(state['phases'].items()):
        records = [r for r in state['jobs'].values() if r['dataset']==dataset and r['stage']==phase]
        if phase not in {'capacity','auxiliary'} or not all(r['state'] in TERMINAL for r in records):
            continue
        if any(r['state']=='failed' for r in records):
            state['phases'][dataset] = 'blocked'
            state.setdefault('phase_failures', {})[dataset] = 'failed '+phase+' run; no retries or dependent launches'
        elif phase == 'capacity':
            winner = select_capacity_winner(records)
            state['capacity_winners'][dataset] = winner['id']
            for job in make_auxiliary_jobs(state['plan'],dataset,winner):
                if job['id'] in state['jobs']:
                    raise ValueError('auxiliary stage already materialized')
                state['jobs'][job['id']] = job
            state['phases'][dataset] = 'auxiliary'
        else:
            state['phases'][dataset] = 'completed'


def build_command(plan, job, output):
    command = [plan['python'],'-u','-m','dialogue_mixer','train','--dataset',job['dataset'],
               '--pickle',job['pickle'],'--output',str(output),'--device','cuda:0','--server','biggpu',
               '--seed',str(plan['seed']),'--epochs',str(job['epochs']),'--batch-size',str(job['batch_size']),
               '--lr',str(job['lr']),'--causal','--selection','test','--no-class-weight',
               '--separate-auxiliary-mask','--auxiliary-context','projection',
               '--temporal-axis','--speaker-decoupling','--dynamic-modality','--auxiliary-entropy']
    values = {k:job[k] for k in ('dim','layers','dropout','auxiliary_weight','modality_dropout')}
    values.update(plan['fixed'])
    for key, value in values.items():
        command.extend(['--'+key.replace('_','-'),str(value)])
    return command


def gpu_status():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                    '--format=csv,noheader,nounits'],text=True)
    devices = {int(i):dict(uuid=u.strip(),free_mib=int(f),pids=set()) for i,u,f in
               (line.split(',') for line in rows.splitlines())}
    assert all(devices[i]['uuid']==uuid for i,uuid in HEALTHY.items())
    rows = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'],text=True)
    for line in rows.splitlines():
        uuid,pid = [part.strip() for part in line.split(',')]
        for i in HEALTHY:
            if uuid == devices[i]['uuid']:
                devices[i]['pids'].add(pid)
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    plan_path = Path(parser.parse_args().plan)
    plan = json.loads(plan_path.read_text())
    root,code = Path(plan['root']),Path(plan['code_root'])
    verifier,state_path = root/'pipeline/verify_result.py',root/'state.json'
    assert plan['server']=='biggpu' and plan['selection']=='test' and plan['seed']==2025
    assert not plan['class_weight'] and plan['separate_auxiliary_mask'] and plan['auxiliary_context']=='projection'
    assert plan['capacity_grid']==dict(dim=[256,384,512],layers=[2,3],dropout=[.3,.5])
    assert plan['auxiliary_grid']==dict(auxiliary_weight=[.1,.2,.3,.5],modality_dropout=[0.,.1,.15])
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY
    assert plan['max_own_per_gpu']==3 and plan['max_total_processes_per_gpu']==4
    assert plan['minimum_free_mib']>=8000 and plan['poll_seconds']==10
    assert plan['fixed']==dict(heads=8,ffn_ratio=4,attention_dropout=.1,weight_decay=.0001,threads=1)
    assert set(plan['datasets'])=={'iemocap','meld'}
    for ds, spec in plan['datasets'].items():
        assert (spec['batch_size'],spec['lr'],spec['epochs'])==((32,.0003,100) if ds=='iemocap' else (8,.0001,50))
        assert Path(spec['pickle']).is_file()
    if state_path.exists():
        raise FileExistsError('existing state; inspect before resubmitting')
    commit = (root/'source_commit.txt').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',commit)
    files = [*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__)]
    assert len(files)>=9 and all(p.is_file() for p in files)
    def hashes():
        return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen = hashes()
    capacity = {d:make_capacity_jobs(plan,d) for d in plan['datasets']}
    order = [n for pair in zip(range(6),range(11,5,-1)) for n in pair]
    initial = [capacity[d][i] for i in order for d in plan['datasets']]
    for job in initial:
        if (root/'runs'/job['id']).exists() or (root/'logs'/f"{job['id']}.log").exists():
            raise FileExistsError(job['id'])
    state = dict(state='running',plan=plan,source_commit=commit,source_sha256=frozen,
                 controller_pid=os.getpid(),started_at=time.time(),capacity_winners={},
                 phases={d:'capacity' for d in plan['datasets']},jobs={j['id']:j for j in initial})
    processes = {}
    def save(initial=False):
        temporary = root/f'.state.{os.getpid()}.tmp'
        with temporary.open('w') as stream:
            json.dump(state,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        if initial:
            os.link(temporary,state_path);temporary.unlink()
        else:
            temporary.replace(state_path)
        counts = dict(Counter(r['state'] for r in state['jobs'].values()))
        summary = dict(state=state['state'],source_commit=commit,phases=state['phases'],counts=counts,
                       capacity_winners=state['capacity_winners'],logical_evaluations_expected=48,
                       new_runs_expected=46,jobs=[])
        for record in state['jobs'].values():
            row = {k:record[k] for k in ('id','dataset','stage','state','dim','layers','dropout','auxiliary_weight','modality_dropout')}
            for key in ('reused_from','output','failure'):
                if key in record:row[key]=record[key]
            if 'result' in record:row.update(record['result']['selected'])
            summary['jobs'].append(row)
        tmp=root/'.summary.tmp';tmp.write_text(json.dumps(summary,indent=2)+'\n');tmp.replace(root/'summary.json')
    def launch(command,environment,path):
        with path.open('x') as log:
            return subprocess.Popen(command,cwd=code,env=dict(os.environ,**environment),stdin=subprocess.DEVNULL,
                                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(initial=True)
    try:
        while True:
            assert hashes()==frozen and (root/'source_commit.txt').read_text().strip()==commit
            for name,process in list(processes.items()):
                status=process.poll()
                if status is None:continue
                record=state['jobs'][name]
                if record['state']=='running' and status==0:
                    command=[plan['python'],str(verifier),'--code',str(code),'--run',record['output']]
                    record.update(state='verifying',returncode=0,training_finished_at=time.time(),verification_command=command)
                    child=launch(command,record['environment'],root/'logs'/f'{name}_verify.log')
                    record['verification_pid']=child.pid;processes[name]=child;save();continue
                verifying=record['state']=='verifying'
                record.update(state='failed',finished_at=time.time())
                record['verification_returncode' if verifying else 'returncode']=status
                if verifying and status==0:
                    result=json.loads((Path(record['output'])/'verification.json').read_text())
                    cfg=json.loads((Path(record['output'])/'config.json').read_text())
                    assert result['state']=='verified' and result['epochs']==record['epochs']
                    assert not cfg['training']['class_weight'] and cfg['class_weights'] is None
                    assert cfg['model']['separate_auxiliary_mask'] and cfg['model']['auxiliary_context']=='projection'
                    assert all(cfg['model'][k] for k in ('temporal_axis','speaker_decoupling','dynamic_modality','auxiliary_entropy'))
                    assert all(cfg['model'][k]==record[k] for k in ('dim','layers','dropout','modality_dropout'))
                    assert cfg['training']['auxiliary_weight']==record['auxiliary_weight']
                    record.update(state='completed',result=result)
                if record['state']=='failed':record['failure']='verification failed' if verifying else 'training failed'
                del processes[name];save()
            advance_phases(state);save()
            pending=[r for r in state['jobs'].values() if r['state']=='queued']
            if not pending and not processes:
                assert all(p in {'completed','blocked'} for p in state['phases'].values())
                state.update(state='completed' if all(p=='completed' for p in state['phases'].values()) else 'failed',finished_at=time.time())
                save();return 0 if state['state']=='completed' else 1
            if pending:
                devices=gpu_status();candidates=[]
                for i in HEALTHY:
                    own={str(p.pid) for n,p in processes.items() if state['jobs'][n]['gpu_index']==i}
                    total=len(own|devices[i]['pids'])
                    if len(own)<plan['max_own_per_gpu'] and total<plan['max_total_processes_per_gpu'] and devices[i]['free_mib']>=plan['minimum_free_mib']:
                        candidates.append((len(own),total,-devices[i]['free_mib'],0 if i in (2,3) else 1,i))
                if candidates:
                    i=min(candidates)[-1];record=pending[0];output=root/'runs'/record['id']
                    if output.exists():raise FileExistsError(output)
                    environment=dict(CUDA_VISIBLE_DEVICES=HEALTHY[i],CUDA_DEVICE_ORDER='PCI_BUS_ID',
                                     OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                    command=build_command(plan,record,output)
                    process=launch(command,environment,root/'logs'/f"{record['id']}.log")
                    record.update(state='running',pid=process.pid,command=command,environment=environment,
                                  output=str(output),gpu_index=i,gpu_uuid=HEALTHY[i],started_at=time.time(),
                                  free_mib_before_launch=devices[i]['free_mib'])
                    processes[record['id']]=process;save()
            time.sleep(plan['poll_seconds'])
    except BaseException as error:
        state.update(state='controller_stopped',error=repr(error),controller_stopped_at=time.time());save();raise


if __name__=='__main__':
    raise SystemExit(main())
