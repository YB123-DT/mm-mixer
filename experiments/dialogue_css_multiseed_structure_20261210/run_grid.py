"""Run24 baseline controls before12 independent structure upgrades on CSS partitions."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HEALTHY = {0:'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',1:'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',
           2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a',
           5:'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62',6:'GPU-e4cafb17-818e-216a-b94a-7440063a9153',
           7:'GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e'}
FLAGS = ('temporal_axis','speaker_decoupling','dynamic_modality','auxiliary_entropy')
FIXED = dict(layers=2,dropout=.5,heads=8,ffn_ratio=4,attention_dropout=.1,auxiliary_weight=.3,
             modality_dropout=.1,weight_decay=.0001,threads=1,lr_scheduler='cosine')

TERMINAL = {'completed','failed','blocked'}


def ready_jobs(jobs):
    baseline=[j for j in jobs if j['stage']=='baseline']
    if all(j['state']=='completed' for j in baseline):
        return [j for j in jobs if j['state']=='queued']
    return [j for j in baseline if j['state']=='queued']


def block_upgrades(jobs):
    baseline=[j for j in jobs if j['stage']=='baseline']
    if not all(j['state'] in TERMINAL for j in baseline) or all(j['state']=='completed' for j in baseline):
        return 0
    blocked=0
    for job in jobs:
        if job['stage']=='upgrade' and job['state']=='queued':
            job.update(state='blocked',failure='baseline stage failed; structure upgrade not launched')
            blocked+=1
    return blocked


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def make_jobs(plan):
    return [dict(id=f'{dataset}_{variant}_seed{seed}',dataset=dataset,variant=variant,seed=seed,
                 policy=dict(spec['policy']),structure=dict(spec['structure']),stage=spec['stage'],
                 dynamic_modality=spec['dynamic_modality'],dim=plan['dim'],state='queued',**plan['datasets'][dataset])
            for variant,spec in plan['variants'].items() for seed in plan['seeds'] for dataset in ('iemocap','meld')]


def build_command(plan,job,output):
    command=[plan['python'],'-u','-m','dialogue_mixer','train','--dataset',job['dataset'],
             '--pickle',job['pickle'],'--output',str(output),'--device','cuda:0','--server','biggpu',
             '--seed',str(job['seed']),'--epochs',str(job['epochs']),'--batch-size',str(job['batch_size']),
             '--lr',str(job['lr']),'--dim',str(job['dim']),'--causal','--selection','test',
             '--no-class-weight','--separate-auxiliary-mask','--auxiliary-context','projection',
             '--temporal-modalities','tav',
             '--auxiliary-supervision' if job['policy']['auxiliary_supervision'] else '--no-auxiliary-supervision',
             '--router-entropy',job['policy']['router_entropy'],'--fusion-entropy',job['policy']['fusion_entropy']]
    command.extend('--'+key.replace('_','-') for key in FLAGS if key!='dynamic_modality')
    command.append('--dynamic-modality' if job['dynamic_modality'] else '--no-dynamic-modality')
    command.extend(['--temporal-upgrade' if job['structure']['temporal_upgrade'] else '--no-temporal-upgrade',
                    '--route-groups',str(job['structure']['route_groups']),
                    '--modality-embedding',job['structure']['modality_embedding']])
    for key,value in plan['fixed'].items():command.extend(['--'+key.replace('_','-'),str(value)])
    return command


def gpu_status():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    devices={int(i):dict(uuid=u.strip(),free_mib=int(f),utilization=int(v),pids=set())
             for i,u,f,v in (line.split(',') for line in rows.splitlines())}
    assert all(devices[i]['uuid']==uuid for i,uuid in HEALTHY.items()), 'GPU UUID inventory changed'
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                  '--format=csv,noheader,nounits'],text=True)
    for line in rows.splitlines():
        uuid,pid=[part.strip() for part in line.split(',')]
        for i in HEALTHY:
            if devices[i]['uuid']==uuid:devices[i]['pids'].add(pid)
    return devices


def validate_result(plan,job,result,cfg):
    assert result['state']=='verified' and result['epochs']==job['epochs']
    assert result['fresh_prediction_replay_exact'] and result['lr_schedule_verified']
    expected=dict(dataset=job['dataset'],dim=256,causal=True,missing_threshold=1e-6,
                  separate_auxiliary_mask=True,auxiliary_context='projection',
                  temporal_modalities='tav',**job['policy'],**job['structure'],
                  **dict.fromkeys(FLAGS,True))
    expected['dynamic_modality']=job['dynamic_modality']
    expected.update({k:v for k,v in FIXED.items() if k in ('layers','dropout','heads','ffn_ratio','attention_dropout','modality_dropout')})
    assert cfg['model']==expected, 'effective model configuration mismatch'
    train=dict(dataset=job['dataset'],pickle=job['pickle'],seed=job['seed'],epochs=job['epochs'],batch_size=32,
               lr=job['lr'],dim=256,selection='test',class_weight=False,causal=True,
               separate_auxiliary_mask=True,auxiliary_context='projection',
               temporal_modalities='tav',**job['policy'],**job['structure'],**dict.fromkeys(FLAGS,True),**FIXED)
    train['dynamic_modality']=job['dynamic_modality']
    assert all(cfg['training'].get(k)==v for k,v in train.items()), 'effective training configuration mismatch'
    assert cfg['effective_auxiliary_policy']==job['policy'], 'effective auxiliary policy mismatch'
    assert cfg['effective_structure_policy']==job['structure'], 'effective structure policy mismatch'
    assert isinstance(cfg['parameter_count'],int) and cfg['parameter_count']>0
    if job['variant']=='A4':
        assert cfg['parameter_count']=={'iemocap':2913848,'meld':2584120}[job['dataset']]
    assert cfg['pickle_sha256']==job['pickle_sha256']
    assert cfg['selection']=='strict_peak_test_wf1' and cfg['class_weight_policy']=='none' and cfg['class_weights'] is None
    assert cfg['train_class_counts']==job['train_class_counts'] and cfg['classes']==job['classes']
    assert len(cfg['train_dialogue_ids'])==job['train_dialogues'] and len(cfg['test_dialogue_ids'])==job['test_dialogues']
    assert ids_digest(cfg['train_dialogue_ids'])==job['train_ids_sha256']
    assert ids_digest(cfg['test_dialogue_ids'])==job['test_ids_sha256']
    assert not set(cfg['train_dialogue_ids'])&set(cfg['test_dialogue_ids'])
    assert sum(cfg['train_class_counts'])==job['train_utterances'] and result['test_samples']==job['test_utterances']
    assert all(cfg['training'].get(k) is None for k in ('train_ids','dev_ids','test_ids'))


def select_gpu(plan,devices,own_pids):
    candidates=[]
    for index in HEALTHY:
        device=devices[index];own=own_pids.get(index,set());total=len(own|device['pids'])
        external=device['pids']-own
        if external and device['utilization']>=plan['max_external_utilization']:continue
        if own and device['utilization']>=plan['max_own_utilization_for_consolidation']:continue
        if (len(own)>=plan['max_own_per_gpu'] or total>=plan['max_total_processes_per_gpu']
                or device['free_mib']<plan['minimum_free_mib']):continue
        candidates.append((0 if own else 1,total,device['utilization'],-device['free_mib'],index))
    return min(candidates)[-1] if candidates else None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',required=True)
    plan_path=Path(parser.parse_args().plan).resolve();plan=json.loads(plan_path.read_text())
    root,code=Path(plan['root']),Path(plan['code_root']);verifier=root/'pipeline/verify_result.py';state_path=root/'state.json'
    assert plan['protocol']=='run_a_three_seed_structure_controls'
    assert plan['server']=='biggpu' and plan['seeds']==[0,1,42] and plan['selection']=='test'
    assert not plan['class_weight'] and plan['separate_auxiliary_mask'] and plan['auxiliary_context']=='projection'
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY and 4 not in HEALTHY
    assert list(plan['variants'])==['A4','A0','A1','static_m','L_upgrade','M_upgrade']
    assert plan['dim']==256 and plan['temporal_modalities']=='tav'
    assert plan['variants']['M_upgrade']['structure']['modality_embedding'] in ('router','input')
    assert plan['fixed']==FIXED
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'],plan['launch_stagger_seconds'])==(3,4,5)
    assert plan['minimum_free_mib']>=8000 and plan['max_external_utilization']==90
    assert [(plan['datasets'][d]['lr'],plan['datasets'][d]['epochs'],plan['datasets'][d]['batch_size'])
            for d in ('iemocap','meld')]==[(.0005,100,32),(.0003,50,32)]
    if state_path.exists():raise FileExistsError('existing state; inspect before resubmitting')
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__).resolve()]
    assert len(files)>=9 and all(p.is_file() for p in files)
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen=hashes();jobs=make_jobs(plan);assert len(jobs)==len({j['id'] for j in jobs})==36
    for job in jobs:
        assert Path(job['pickle']).is_file()
        for path in (root/'runs'/job['id'],root/'logs'/f"{job['id']}.log",root/'logs'/f"{job['id']}_verify.log"):
            if path.exists():raise FileExistsError(path)
    (root/'logs').mkdir(exist_ok=True);(root/'runs').mkdir(exist_ok=True)
    state=dict(state='running',plan=plan,source_commit=commit,source_sha256=frozen,
               controller_pid=os.getpid(),started_at=time.time(),jobs={j['id']:j for j in jobs});processes={}
    def save(initial=False):
        temporary=root/f'.state.{os.getpid()}.tmp'
        with temporary.open('w') as stream:
            json.dump(state,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        if initial:os.link(temporary,state_path);temporary.unlink()
        else:temporary.replace(state_path)
        summary=dict(state=state['state'],source_commit=commit,seeds=plan['seeds'],
                     counts=dict(Counter(j['state'] for j in state['jobs'].values())),jobs=list(state['jobs'].values()))
        tmp=root/'.summary.tmp';tmp.write_text(json.dumps(summary,indent=2)+'\n');tmp.replace(root/'summary.json')
    def launch(command,environment,path):
        with path.open('x') as log:
            return subprocess.Popen(command,cwd=code,env=dict(os.environ,**environment),stdin=subprocess.DEVNULL,
                                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(initial=True);last_launch=0
    try:
        while True:
            assert hashes()==frozen and (root/'source_commit.txt').read_text().strip()==commit, 'frozen source changed'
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
                record['failure']='verification failed' if verifying else 'training failed'
                if verifying and status==0:
                    try:
                        result=json.loads((Path(record['output'])/'verification.json').read_text())
                        cfg=json.loads((Path(record['output'])/'config.json').read_text())
                        validate_result(plan,record,result,cfg)
                        assert cfg['source_commit']==commit
                        record.update(state='completed',result=result,parameter_count=cfg['parameter_count']);record.pop('failure')
                    except (AssertionError,KeyError,ValueError,OSError) as error:record['failure']=repr(error)
                del processes[name];save()
            records=list(state['jobs'].values())
            if block_upgrades(records):save()
            pending=ready_jobs(records)
            if all(j['state'] in TERMINAL for j in records) and not processes:
                state.update(state='completed' if all(j['state']=='completed' for j in state['jobs'].values()) else 'failed',finished_at=time.time())
                save();return 0 if state['state']=='completed' else 1
            if pending and time.time()-last_launch>=plan['launch_stagger_seconds']:
                devices=gpu_status()
                own={i:{str(p.pid) for n,p in processes.items() if state['jobs'][n]['gpu_index']==i} for i in HEALTHY}
                i=select_gpu(plan,devices,own)
                if i is not None:
                    record=pending[0];output=root/'runs'/record['id']
                    if output.exists():raise FileExistsError(output)
                    environment=dict(CUDA_VISIBLE_DEVICES=HEALTHY[i],CUDA_DEVICE_ORDER='PCI_BUS_ID',
                                     OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                    command=build_command(plan,record,output);process=launch(command,environment,root/'logs'/f"{record['id']}.log")
                    record.update(state='running',pid=process.pid,command=command,environment=environment,output=str(output),
                                  gpu_index=i,gpu_uuid=HEALTHY[i],started_at=time.time(),free_mib_before_launch=devices[i]['free_mib'])
                    processes[record['id']]=process;last_launch=time.time();save()
            time.sleep(plan['poll_seconds'])
    except BaseException as error:
        state.update(state='controller_stopped',error=repr(error),controller_stopped_at=time.time());save();raise


if __name__=='__main__':
    raise SystemExit(main())
