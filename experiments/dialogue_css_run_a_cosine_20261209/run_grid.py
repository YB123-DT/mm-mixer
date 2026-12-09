"""Run the twelve fixed Run A cosine-scheduler settings, then verify each result."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HEALTHY = {0:'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',
           1:'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',
           2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',
           3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a'}


def make_jobs(plan):
    jobs=[]
    for index in range(4):
        for dataset,dim in (('iemocap',256),('meld',256),('iemocap',512)):
            spec=plan['datasets'][dataset]
            lr=spec['learning_rates'][index]
            jobs.append(dict(id=f'{dataset}_d{dim}_lr{lr:.0e}',dataset=dataset,dim=dim,lr=lr,
                             epochs=spec['epochs'],batch_size=32,pickle=spec['pickle'],state='queued'))
    return jobs


def build_command(plan,job,output):
    command=[plan['python'],'-u','-m','dialogue_mixer','train','--dataset',job['dataset'],
             '--pickle',job['pickle'],'--output',str(output),'--device','cuda:0','--server','biggpu',
             '--seed',str(plan['seed']),'--epochs',str(job['epochs']),'--batch-size','32',
             '--lr',str(job['lr']),'--dim',str(job['dim']),'--causal','--selection','test',
             '--no-class-weight','--separate-auxiliary-mask','--auxiliary-context','projection',
             '--temporal-axis','--speaker-decoupling','--dynamic-modality','--auxiliary-entropy']
    for key,value in plan['fixed'].items():
        command.extend(['--'+key.replace('_','-'),str(value)])
    return command


def gpu_status():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    devices={int(i):dict(uuid=u.strip(),free_mib=int(f),pids=set())
             for i,u,f in (line.split(',') for line in rows.splitlines())}
    assert all(devices[i]['uuid']==uuid for i,uuid in HEALTHY.items())
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                  '--format=csv,noheader,nounits'],text=True)
    for line in rows.splitlines():
        uuid,pid=[part.strip() for part in line.split(',')]
        for i in HEALTHY:
            if devices[i]['uuid']==uuid:devices[i]['pids'].add(pid)
    return devices


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',required=True)
    plan_path=Path(parser.parse_args().plan);plan=json.loads(plan_path.read_text())
    root,code=Path(plan['root']),Path(plan['code_root'])
    verifier,state_path=root/'pipeline/verify_result.py',root/'state.json'
    assert plan['server']=='biggpu' and plan['seed']==2025 and plan['selection']=='test'
    assert not plan['class_weight'] and plan['separate_auxiliary_mask'] and plan['auxiliary_context']=='projection'
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'],plan['poll_seconds'])==(3,4,10)
    assert plan['minimum_free_mib']>=8000
    assert plan['datasets']['iemocap']['learning_rates']==[.0002,.0003,.0004,.0005]
    assert plan['datasets']['meld']['learning_rates']==[.00001,.00003,.00005,.0001]
    assert (plan['datasets']['iemocap']['epochs'],plan['datasets']['meld']['epochs'])==(100,50)
    assert plan['datasets']['iemocap']['dimensions']==[256,512] and plan['datasets']['meld']['dimensions']==[256]
    assert all(spec['batch_size']==32 for spec in plan['datasets'].values())
    assert all(spec['batch_size']==32 for spec in plan['datasets'].values())
    assert plan['datasets']['iemocap']['dimensions']==[256,512] and plan['datasets']['meld']['dimensions']==[256]
    assert plan['fixed']==dict(layers=2,dropout=.5,heads=8,ffn_ratio=4,attention_dropout=.1,
                               auxiliary_weight=.3,modality_dropout=.1,weight_decay=.0001,threads=1,lr_scheduler='cosine')
    if state_path.exists():raise FileExistsError('existing state; inspect before resubmitting')
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__)]
    assert len(files)>=9 and all(p.is_file() for p in files)
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen=hashes();jobs=make_jobs(plan)
    assert len(jobs)==len({j['id'] for j in jobs})==12
    for job in jobs:
        assert Path(job['pickle']).is_file()
        for path in (root/'runs'/job['id'],root/'logs'/f"{job['id']}.log",root/'logs'/f"{job['id']}_verify.log"):
            if path.exists():raise FileExistsError(path)
    state=dict(state='running',plan=plan,source_commit=commit,source_sha256=frozen,
               controller_pid=os.getpid(),started_at=time.time(),jobs={j['id']:j for j in jobs})
    processes={}
    def save(initial=False):
        temporary=root/f'.state.{os.getpid()}.tmp'
        with temporary.open('w') as stream:
            json.dump(state,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        if initial:os.link(temporary,state_path);temporary.unlink()
        else:temporary.replace(state_path)
        summary=dict(state=state['state'],source_commit=commit,seed=plan['seed'],fixed=plan['fixed'],
                     counts=dict(Counter(j['state'] for j in state['jobs'].values())),jobs=[])
        for record in state['jobs'].values():
            row={k:record[k] for k in ('id','dataset','state','dim','lr','epochs','batch_size')}
            for key in ('output','failure','parameter_count'):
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
                verifying=record['state']=='verifying';record.update(state='failed',finished_at=time.time())
                record['verification_returncode' if verifying else 'returncode']=status
                if verifying and status==0:
                    result=json.loads((Path(record['output'])/'verification.json').read_text())
                    cfg=json.loads((Path(record['output'])/'config.json').read_text())
                    assert result['state']=='verified' and result['epochs']==record['epochs']
                    assert result['lr_schedule_verified']
                    assert cfg['training']['lr_scheduler']=='cosine' and not cfg['training']['class_weight']
                    assert cfg['model']['separate_auxiliary_mask'] and cfg['model']['auxiliary_context']=='projection'
                    assert all(cfg['model'][k] for k in ('temporal_axis','speaker_decoupling','dynamic_modality','auxiliary_entropy'))
                    assert cfg['model']['dim']==record['dim'] and cfg['model']['layers']==2 and cfg['model']['dropout']==.5
                    assert cfg['training']['lr']==record['lr'] and cfg['training']['batch_size']==32
                    assert cfg['training']['auxiliary_weight']==.3 and cfg['model']['modality_dropout']==.1
                    record.update(state='completed',result=result,parameter_count=cfg.get('parameter_count'))
                if record['state']=='failed':record['failure']='verification failed' if verifying else 'training failed'
                del processes[name];save()
            pending=[j for j in state['jobs'].values() if j['state']=='queued']
            if not pending and not processes:
                state.update(state='completed' if all(j['state']=='completed' for j in state['jobs'].values()) else 'failed',finished_at=time.time())
                save();return 0 if state['state']=='completed' else 1
            if pending:
                devices=gpu_status();candidates=[]
                for i in HEALTHY:
                    own={str(p.pid) for n,p in processes.items() if state['jobs'][n]['gpu_index']==i}
                    total=len(own|devices[i]['pids'])
                    if len(own)<3 and total<4 and devices[i]['free_mib']>=plan['minimum_free_mib']:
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
