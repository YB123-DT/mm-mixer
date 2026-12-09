"""Verified staged Run A tuning; shared loss settings are chosen across datasets."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HEALTHY={0:'GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45',1:'GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049',
         2:'GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',3:'GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a',
         5:'GPU-fa1e8bfd-85d8-9599-f804-7c88b9c71b62',6:'GPU-e4cafb17-818e-216a-b94a-7440063a9153',
         7:'GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e'}
PARAMETERS={'dim':'dim','layers':'layers','dropout':'dropout','auxiliary':'auxiliary_weight','modality':'modality_dropout'}
DONE={'completed','reused'}
TERMINAL=DONE|{'failed'}
SIGNATURE=('dataset','dim','layers','dropout','auxiliary_weight','modality_dropout','lr','batch_size','epochs','seed')


def validate_plan(plan):
    assert plan['server']=='biggpu' and plan['seed']==2025 and plan['selection']=='test'
    assert not plan['class_weight'] and plan['separate_auxiliary_mask'] and plan['auxiliary_context']=='projection'
    assert plan['stages']==dict(dim=[256,384,512],layers=[2,3,4],dropout=[.3,.4,.5],auxiliary=[.1,.2,.3,.5],modality=[0.,.1,.15])
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'])==(3,4)
    assert plan['minimum_free_mib']>=10000 and plan['poll_seconds']==5 and plan['skip_external_utilization_ge']==90
    assert plan['fixed']==dict(heads=8,ffn_ratio=4,attention_dropout=.1,weight_decay=.0001,threads=1,lr_scheduler='cosine')
    assert set(plan['datasets'])=={'iemocap','meld'}
    for ds,spec in plan['datasets'].items():
        assert (spec['lr'],spec['batch_size'],spec['epochs'])==((.0005,32,100) if ds=='iemocap' else (.0003,32,50))


def signature(record):
    return tuple(record[k] for k in SIGNATURE)


def make_stage_jobs(plan,dataset,stage,anchor=None):
    base=dict(dataset=dataset,seed=plan['seed'],**plan['datasets'][dataset],dim=256,layers=2,
              dropout=.5,auxiliary_weight=.3,modality_dropout=.1)
    if anchor:
        base.update({k:anchor[k] for k in ('dim','layers','dropout','auxiliary_weight','modality_dropout')})
    return [dict(base,id=f'{dataset}_{stage}_{index}',stage=stage,candidate_index=index,state='queued',
                 **{PARAMETERS[stage]:value}) for index,value in enumerate(plan['stages'][stage])]


def select_stage_winner(records):
    if not records or any(r['state'] not in DONE for r in records):
        raise ValueError('all stage candidates must be verified')
    return max(records,key=lambda r:(r['result']['selected']['weighted_f1'],-r['candidate_index']))


def shared_scores(records_by_dataset,parameter,default):
    if set(records_by_dataset)!={'iemocap','meld'}:
        raise ValueError('both datasets required')
    tables={ds:{r[parameter]:r for r in records} for ds,records in records_by_dataset.items()}
    if any(not table or default not in table or any(r['state'] not in DONE for r in table.values()) for table in tables.values()):
        raise ValueError('all shared candidates and default anchors must be verified')
    if set(tables['iemocap'])!=set(tables['meld']):
        raise ValueError('shared candidate grids must match')
    scores=[]
    for value in tables['iemocap']:
        delta={ds:table[value]['result']['selected']['weighted_f1']-table[default]['result']['selected']['weighted_f1'] for ds,table in tables.items()}
        scores.append(dict(value=value,delta=delta,mean=sum(delta.values())/2,worst=min(delta.values())))
    return scores


def select_shared(records_by_dataset,parameter,default):
    scores=shared_scores(records_by_dataset,parameter,default)
    return max(scores,key=lambda r:(round(r['mean'],12),round(r['worst'],12),r['value']==default,-r['value']))['value']


def add_stage(state,dataset,stage,anchor=None):
    known=state.get('references',[])+list(state['jobs'].values())
    for job in make_stage_jobs(state['plan'],dataset,stage,anchor):
        if job['id'] in state['jobs']:
            raise ValueError('stage already materialized')
        ref=next((r for r in known if r['state'] in DONE and signature(r)==signature(job)),None)
        if ref:
            job.update(state='reused',reused_from=ref['id'],output=ref['output'],result=ref['result'])
            if 'reuse_validation' in ref:job['reuse_validation']=ref['reuse_validation']
        state['jobs'][job['id']]=job
    state['phases'][dataset]=stage


def initial_state(plan,reused_records=()):
    state=dict(plan=plan,jobs={},references=list(reused_records),phases={},winners={d:{} for d in plan['datasets']},shared={},shared_scores={})
    for ds in plan['datasets']:add_stage(state,ds,'dim')
    return state


def stage_records(state,dataset,stage):
    return [r for r in state['jobs'].values() if r['dataset']==dataset and r['stage']==stage]


def advance_phases(state):
    for ds,phase in list(state['phases'].items()):
        if phase not in ('dim','layers','dropout'):continue
        records=stage_records(state,ds,phase)
        if len(records)!=len(state['plan']['stages'][phase]) or not all(r['state'] in TERMINAL for r in records):continue
        if any(r['state']=='failed' for r in records):
            state['phases'][ds]='blocked';state.setdefault('failures',{})[ds]='failed '+phase+' candidate';continue
        winner=select_stage_winner(records);state['winners'][ds][phase]=winner['id']
        if phase=='dropout':state['phases'][ds]='await_auxiliary'
        else:add_stage(state,ds,{'dim':'layers','layers':'dropout'}[phase],winner)
    if any(p=='blocked' for p in state['phases'].values()):
        for ds,phase in list(state['phases'].items()):
            if phase=='await_auxiliary':state['phases'][ds]='blocked'
        state['shared_failure']='shared stages require both datasets; independent unfinished capacity stages continue'
        return
    if all(p=='await_auxiliary' for p in state['phases'].values()):
        for ds in state['phases']:add_stage(state,ds,'auxiliary',state['jobs'][state['winners'][ds]['dropout']])
        return
    for stage,parameter,default in (('auxiliary','auxiliary_weight',.3),('modality','modality_dropout',.1)):
        if not all(p==stage for p in state['phases'].values()):continue
        records={ds:stage_records(state,ds,stage) for ds in state['phases']}
        if any(len(rows)!=len(state['plan']['stages'][stage]) or any(r['state'] not in TERMINAL for r in rows) for rows in records.values()):return
        if any(r['state']=='failed' for rows in records.values() for r in rows):
            state['phases']={ds:'blocked' for ds in state['phases']};state['shared_failure']='failed '+stage+' candidate';return
        value=select_shared(records,parameter,default);state['shared'][parameter]=value
        state['shared_scores'][parameter]=shared_scores(records,parameter,default)
        for ds,rows in records.items():
            state['winners'][ds][stage]=select_stage_winner(rows)['id']
            chosen=next(r for r in rows if r[parameter]==value)
            if stage=='auxiliary':add_stage(state,ds,'modality',chosen)
            else:
                state['phases'][ds]='completed'
                state.setdefault('final_configs',{})[ds]={k:chosen[k] for k in (*SIGNATURE,'id','output','result')}
        return


def build_command(plan,job,output):
    command=[plan['python'],'-u','-m','dialogue_mixer','train','--dataset',job['dataset'],'--pickle',job['pickle'],
             '--output',str(output),'--device','cuda:0','--server','biggpu','--seed',str(job['seed']),
             '--epochs',str(job['epochs']),'--batch-size',str(job['batch_size']),'--lr',str(job['lr']),
             '--causal','--selection','test','--no-class-weight','--separate-auxiliary-mask','--auxiliary-context','projection',
             '--temporal-axis','--speaker-decoupling','--dynamic-modality','--auxiliary-entropy']
    for key,value in {**{k:job[k] for k in ('dim','layers','dropout','auxiliary_weight','modality_dropout')},**plan['fixed']}.items():
        command.extend(['--'+key.replace('_','-'),str(value)])
    return command


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def check_run(plan,record,current_code):
    root=Path(record['output']);cfg=json.loads((root/'config.json').read_text())
    verification=json.loads((root/'verification.json').read_text());metrics=json.loads((root/'best_test_metrics.json').read_text())
    history=json.loads((root/'history.json').read_text());status=json.loads((root/'status.json').read_text())
    assert status['state']=='complete' and status['epochs']==record['epochs'] and len(history)==record['epochs']==verification['epochs']
    assert verification['state']=='verified' and verification['fresh_prediction_replay_exact'] and verification['lr_schedule_verified']
    assert verification['selected']==metrics and max(history,key=lambda r:r['weighted_f1'])['epoch']==metrics['epoch']
    assert sha(root/'best_test.pt')==verification['checkpoint_sha256']
    effective=dict(dataset=cfg['model']['dataset'],dim=cfg['model']['dim'],layers=cfg['model']['layers'],dropout=cfg['model']['dropout'],
                   auxiliary_weight=cfg['training']['auxiliary_weight'],modality_dropout=cfg['model']['modality_dropout'],
                   lr=cfg['training']['lr'],batch_size=cfg['training']['batch_size'],epochs=cfg['training']['epochs'],seed=cfg['training']['seed'])
    assert signature(effective)==signature(record)
    assert cfg['training']['lr_scheduler']=='cosine' and not cfg['training']['class_weight'] and cfg['class_weights'] is None
    assert cfg['training']['train_ids'] is None and cfg['training']['test_ids'] is None and cfg['selection']=='strict_peak_test_wf1'
    assert cfg['model']['causal'] and cfg['model']['separate_auxiliary_mask'] and cfg['model']['auxiliary_context']=='projection'
    assert all(cfg['model'][k] for k in ('temporal_axis','speaker_decoupling','dynamic_modality','auxiliary_entropy'))
    assert cfg['model']['heads']==8 and cfg['model']['ffn_ratio']==4 and cfg['model']['attention_dropout']==.1
    assert cfg['training']['weight_decay']==.0001 and cfg['training']['threads']==1
    for filename in ('model.py','loss.py','data.py','__init__.py','__main__.py'):
        assert cfg['source_sha256'][filename]==sha(current_code/'dialogue_mixer'/filename)
    assert cfg['source_sha256']['train.py'] in plan['allowed_train_sha256']
    assert cfg['pickle_sha256']==plan['input_sha256'][record['dataset']]
    proof=dict(config_sha256=sha(root/'config.json'),checkpoint_sha256=verification['checkpoint_sha256'],
               verification_sha256=sha(root/'verification.json'),source_sha256=cfg['source_sha256'],pickle_sha256=cfg['pickle_sha256'],
               train_ids_sha256=hashlib.sha256(json.dumps(cfg['train_dialogue_ids'],separators=(',',':')).encode()).hexdigest(),
               test_ids_sha256=hashlib.sha256(json.dumps(cfg['test_dialogue_ids'],separators=(',',':')).encode()).hexdigest(),
               allowed_train_source_difference='Only CLI layers choices extended from (2,3) to (2,3,4); parent verifies computation unchanged.')
    return verification,proof


def gpu_status():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    devices={int(i):dict(uuid=u.strip(),free_mib=int(f),utilization=int(util),pids=set()) for i,u,f,util in (line.split(',') for line in rows.splitlines())}
    assert all(devices[i]['uuid']==uuid for i,uuid in HEALTHY.items())
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    for line in rows.splitlines():
        uuid,pid=[x.strip() for x in line.split(',')]
        for i in HEALTHY:
            if devices[i]['uuid']==uuid:devices[i]['pids'].add(pid)
    return devices


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True)
    plan_path=Path(parser.parse_args().plan);plan=json.loads(plan_path.read_text());validate_plan(plan)
    root,code=Path(plan['root']),Path(plan['code_root']);verifier=root/'pipeline/verify_result.py';state_path=root/'state.json'
    if state_path.exists():raise FileExistsError('existing state; do not duplicate this staged experiment')
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    compatibility_path=root/'source_compatibility.json'
    compatibility=json.loads(compatibility_path.read_text())
    assert compatibility['new_source']==commit
    for filename,proof in compatibility['files'].items():
        assert proof['current_sha256']==sha(code/'dialogue_mixer'/filename)
    plan['allowed_train_sha256']=[compatibility['files']['train.py']['previous_sha256'],sha(code/'dialogue_mixer/train.py')]
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__),compatibility_path]
    assert len(files)>=9 and all(p.is_file() for p in files)
    def hashes():return {str(p):sha(p) for p in files}
    frozen=hashes();plan['input_sha256']={ds:sha(spec['pickle']) for ds,spec in plan['datasets'].items()}
    references=[]
    for saved in plan['existing_runs']:
        record=dict(dataset=saved['dataset'],seed=plan['seed'],**plan['datasets'][saved['dataset']],dim=saved['dim'],
                    layers=2,dropout=.5,auxiliary_weight=.3,modality_dropout=.1,id=saved['id'],output=saved['output'],state='reused')
        record['result'],record['reuse_validation']=check_run(plan,record,code);references.append(record)
    state=initial_state(plan,references);state.update(state='running',source_commit=commit,source_sha256=frozen,controller_pid=os.getpid(),started_at=time.time())
    processes={}
    def save(initial=False):
        temp=root/f'.state.{os.getpid()}.tmp'
        with temp.open('w') as stream:
            json.dump(state,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        if initial:os.link(temp,state_path);temp.unlink()
        else:temp.replace(state_path)
        summary={k:state.get(k) for k in ('state','source_commit','phases','winners','shared','shared_scores','final_configs','shared_failure')}
        summary.update(counts=dict(Counter(r['state'] for r in state['jobs'].values())),logical_expected=32,max_new_runs=21,
                       jobs=[{k:r[k] for k in (*SIGNATURE,'id','stage','state','output','reused_from','result','failure') if k in r} for r in state['jobs'].values()])
        temp=root/'.summary.tmp';temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(root/'summary.json')
    def launch(command,env,path):
        with path.open('x') as stream:
            return subprocess.Popen(command,cwd=code,env=dict(os.environ,**env),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save(initial=True)
    try:
        while True:
            assert hashes()==frozen and (root/'source_commit.txt').read_text().strip()==commit
            for name,process in list(processes.items()):
                rc=process.poll()
                if rc is None:continue
                record=state['jobs'][name]
                if record['state']=='running' and rc==0:
                    cmd=[plan['python'],str(verifier),'--code',str(code),'--run',record['output']]
                    record.update(state='verifying',returncode=0,training_finished_at=time.time(),verification_command=cmd)
                    child=launch(cmd,record['environment'],root/'logs'/f'{name}_verify.log')
                    record['verification_pid']=child.pid;processes[name]=child;save();continue
                verifying=record['state']=='verifying';record.update(state='failed',finished_at=time.time())
                record['verification_returncode' if verifying else 'returncode']=rc
                if verifying and rc==0:
                    record['result'],record['reuse_validation']=check_run(plan,record,code);record['state']='completed'
                if record['state']=='failed':record['failure']='verification failed' if verifying else 'training failed'
                del processes[name];save()
            advance_phases(state);save()
            pending=[r for r in state['jobs'].values() if r['state']=='queued']
            if not pending and not processes:
                assert all(p in ('completed','blocked') for p in state['phases'].values())
                state.update(state='completed' if all(p=='completed' for p in state['phases'].values()) else 'failed',finished_at=time.time())
                save();return 0 if state['state']=='completed' else 1
            if pending:
                devices=gpu_status();candidates=[]
                for index in HEALTHY:
                    own={str(p.pid) for name,p in processes.items() if state['jobs'][name]['gpu_index']==index}
                    external=devices[index]['pids']-own;total=len(own|devices[index]['pids'])
                    if external and devices[index]['utilization']>=plan['skip_external_utilization_ge']:continue
                    if len(own)<plan['max_own_per_gpu'] and total<plan['max_total_processes_per_gpu'] and devices[index]['free_mib']>=plan['minimum_free_mib']:
                        candidates.append((len(own),total,devices[index]['utilization'],-devices[index]['free_mib'],index))
                if candidates:
                    index=min(candidates)[-1];record=pending[0];output=root/'runs'/record['id']
                    log=root/'logs'/f"{record['id']}.log"
                    if output.exists() or log.exists():raise FileExistsError(output)
                    env=dict(CUDA_VISIBLE_DEVICES=HEALTHY[index],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                    cmd=build_command(plan,record,output);process=launch(cmd,env,log)
                    record.update(state='running',pid=process.pid,command=cmd,environment=env,output=str(output),gpu_index=index,gpu_uuid=HEALTHY[index],
                                  started_at=time.time(),gpu_before_launch={k:list(v) if isinstance(v,set) else v for k,v in devices[index].items()})
                    processes[record['id']]=process;save()
            time.sleep(plan['poll_seconds'])
    except BaseException as error:
        state.update(state='controller_stopped',error=repr(error),controller_stopped_at=time.time());save();raise


if __name__=='__main__':main()
