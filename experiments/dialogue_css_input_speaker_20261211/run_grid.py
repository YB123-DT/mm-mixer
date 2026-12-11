"""Run input feature dropout0.2 against fixed raw F1-linear references."""
import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

REFERENCE_SHA256='6034eaef33f9c059bed4fae904a105b0a38b369e541013818fa8c6749a779bbd'
REFERENCE_PATH=Path(__file__).resolve().with_name('extended_queue_reference.py')
if not REFERENCE_PATH.exists():
    REFERENCE_PATH=Path(__file__).resolve().parent.parent/'dialogue_css_extended_axes_20261210/run_grid.py'
assert hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest()==REFERENCE_SHA256, 'pinned queue reference changed'
_spec=importlib.util.spec_from_file_location('pinned_extended_queue',REFERENCE_PATH)
_reference=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_reference)
HEALTHY=_reference.HEALTHY
FIXED=_reference.FIXED
TERMINAL=_reference.TERMINAL
ids_digest=_reference.ids_digest
fit_ids_digest=_reference.fit_ids_digest
ready_jobs=_reference.ready_jobs
block_dependent_jobs=_reference.block_dependent_jobs
gpu_status=_reference.gpu_status
select_gpu=_reference.select_gpu


def make_jobs(plan):
    return [dict(id=f'{dataset}_{variant}_seed{seed}',dataset=dataset,variant=variant,seed=seed,state='queued',dim=plan['dim'],
                 **spec,**plan['datasets'][dataset],normalization_stats=None,normalization_sha256=None,normalization_counts=None)
            for variant,spec in plan['variants'].items() for seed in plan['seeds'] for dataset in ('iemocap','meld')]


def build_command(plan,job,output):
    command=_reference.build_command(plan,job,output)+['--ffn-sharing','shared',
        '--temporal-mechanism',job['temporal_mechanism'],
        '--speaker-transition' if job['speaker_transition'] else '--no-speaker-transition',
        '--rdrop-alpha',str(job['rdrop_alpha']),'--no-gated-static-m','--input-dropout',str(job['input_dropout'])]
    if job['av_classifier_weight_decay'] is not None:
        command+=['--av-classifier-weight-decay',str(job['av_classifier_weight_decay'])]
    return command


def expected_delta(job):
    delta=job['parameter_delta']
    return delta[job['dataset']] if isinstance(delta,dict) else delta


def validate_result(plan,job,result,cfg):
    assert result.get('class_weight_verified') is True
    assert cfg['model']['gated_static_m'] is cfg['training']['gated_static_m'] is cfg['effective_gated_static_m'] is False
    assert cfg['model']['input_dropout']==cfg['training']['input_dropout']==cfg['effective_input_dropout']==job['input_dropout']==.2
    expected={k:job[k] for k in ('temporal_mechanism','speaker_transition','av_classifier_weight_decay','rdrop_alpha')}
    expected['rdrop_shared_modality_mask']=job['rdrop_alpha']>0
    assert cfg['effective_mechanism_policy']==expected
    for k in ('temporal_mechanism','speaker_transition'):
        assert cfg['model'][k]==job[k] and cfg['training'][k]==job[k]
    for k in ('av_classifier_weight_decay','rdrop_alpha'):
        assert cfg['training'][k]==job[k]
    assert cfg['model']['ffn_sharing']==cfg['training']['ffn_sharing']==cfg['effective_ffn_sharing']=='shared'
    assert cfg['training']['class_weight'] is False and cfg['class_weight_policy']=='none' and cfg['class_weights'] is None
    assert cfg['training'].get('class_weight_power') is None and cfg.get('class_weight_power') is None
    assert cfg.get('normalization') is None
    legacy=dict(cfg,model={k:v for k,v in cfg['model'].items() if k not in ('ffn_sharing','temporal_mechanism','speaker_transition','gated_static_m','input_dropout')})
    _reference.validate_result(plan,job,result,legacy)
    assert cfg['parameter_count']==job['reference_parameter_count']+expected_delta(job)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',required=True)
    plan_path=Path(parser.parse_args().plan).resolve();plan=json.loads(plan_path.read_text())
    root,code=Path(plan['root']),Path(plan['code_root']);verifier=root/'pipeline/verify_result.py';state_path=root/'state.json'
    assert plan['protocol']=='f1linear_input_dropout20' and plan['server']=='biggpu'
    assert plan['seeds']==[0,1,42] and plan['selection']=='test' and plan['fixed']==FIXED
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY and 4 not in HEALTHY
    assert list(plan['variants'])==['InputD20']
    assert plan['dim']==256 and plan['temporal_modalities']=='tav'
    assert plan['queue_reference_sha256']==REFERENCE_SHA256 and Path(plan['queue_reference_path']).resolve()==REFERENCE_PATH.resolve()
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'],plan['launch_stagger_seconds'])==(3,4,5)
    assert plan['minimum_free_mib']>=8000 and plan['max_external_utilization']==90
    assert [(plan['datasets'][d]['lr'],plan['datasets'][d]['epochs'],plan['datasets'][d]['batch_size']) for d in ('iemocap','meld')]==[(.0005,100,32),(.0003,50,32)]
    proof_path=Path(plan['probe_verification']['path']);proof_raw=proof_path.read_bytes()
    assert hashlib.sha256(proof_raw).hexdigest()==plan['probe_verification']['sha256']
    proof=json.loads(proof_raw)
    assert proof['state']=='verified' and len(proof['runs'])==2
    assert {(r['dataset'],r['variant']) for r in proof['runs']}=={(d,v) for d in ('iemocap','meld') for v in plan['variants']}
    if state_path.exists():raise FileExistsError('existing state; inspect before resubmitting')
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    assert hashlib.sha256(Path(plan['raw_reference_snapshot']).read_bytes()).hexdigest()==plan['raw_reference_sha256']
    assert proof['source_commit']==commit
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__).resolve(),REFERENCE_PATH,Path(plan['raw_reference_snapshot']),proof_path]
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen=hashes();jobs=make_jobs(plan);assert len(jobs)==len({j['id'] for j in jobs})==6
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
            if block_dependent_jobs(records):save()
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
