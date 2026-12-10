"""Run six raw-input F1-linear causal depthwise-convolution controls."""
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
    return _reference.build_command(plan,job,output)+['--ffn-sharing','shared','--temporal-conv']


def validate_result(plan,job,result,cfg):
    assert result.get('class_weight_verified') is True
    assert cfg['model']['temporal_conv'] is True and cfg['training']['temporal_conv'] is True
    assert cfg['effective_temporal_conv'] is True and job['temporal_conv'] is True
    assert cfg['model']['ffn_sharing']==cfg['training']['ffn_sharing']==cfg['effective_ffn_sharing']==job['ffn_sharing']
    assert cfg['training']['class_weight'] is False and cfg['class_weight_policy']=='none' and cfg['class_weights'] is None
    assert cfg['training'].get('class_weight_power') is None and cfg.get('class_weight_power') is None and cfg['class_weight_ratio'] is None
    assert cfg['training'].get('normalization_stats') is None and cfg['training'].get('normalization_modalities','')=='' and cfg.get('normalization') is None
    # The new FFN mode is checked before reusing the pinned reference's exact
    # raw-data, fusion, temporal, mask, selection and replay validation.
    legacy=dict(cfg,model={k:v for k,v in cfg['model'].items() if k not in ('ffn_sharing','temporal_conv')})
    _reference.validate_result(plan,job,result,legacy)
    assert cfg['parameter_count']==job['reference_parameter_count']+job['parameter_delta'], 'unexpected architecture parameters'


def validate_attention_prerequisite(payload,check_files=True):
    assert payload['state']=='verified' and payload['checkpoint_count']==payload['exact_tav_replays']==6
    assert payload['model']=='F1_linear' and payload['seeds']==[0,1,42]
    assert re.fullmatch('[0-9a-f]{40}',payload['source_commit'])
    records=payload['records'];assert len(records)==6
    assert {(r['dataset'],r['seed']) for r in records}=={(d,s) for d in ('iemocap','meld') for s in (0,1,42)}
    assert all(r['tav_replay_exact'] is True and re.fullmatch('[0-9a-f]{64}',r['checkpoint_sha256']) for r in records)
    assert re.fullmatch('[0-9a-f]{64}',payload['summary_sha256'])
    if check_files:
        assert hashlib.sha256(Path(payload['summary_path']).read_bytes()).hexdigest()==payload['summary_sha256']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',required=True)
    plan_path=Path(parser.parse_args().plan).resolve();plan=json.loads(plan_path.read_text())
    root,code=Path(plan['root']),Path(plan['code_root']);verifier=root/'pipeline/verify_result.py';state_path=root/'state.json'
    assert plan['protocol']=='f1linear_causal_depthwise_conv_k3_controls' and plan['server']=='biggpu'
    assert plan['seeds']==[0,1,42] and plan['selection']=='test' and plan['fixed']==FIXED
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY and 4 not in HEALTHY
    assert list(plan['variants'])==['L1'] and plan['temporal_conv_kernel_size']==3
    for name,mode,delta in [('L1','shared',1536)]:
        assert plan['variants'][name]==dict(stage=0,fusion_mode='concat',classifier_head='linear',static_groups=1,
            temporal_sharing='shared',normalization_modalities='',ffn_sharing=mode,temporal_conv=True,class_weight=False,class_weight_power=None,parameter_delta=delta)
    assert plan['dim']==256 and plan['temporal_modalities']=='tav'
    assert plan['queue_reference_sha256']==REFERENCE_SHA256 and Path(plan['queue_reference_path']).resolve()==REFERENCE_PATH.resolve()
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'],plan['launch_stagger_seconds'])==(3,4,5)
    assert plan['minimum_free_mib']>=8000 and plan['max_external_utilization']==90
    assert [(plan['datasets'][d]['lr'],plan['datasets'][d]['epochs'],plan['datasets'][d]['batch_size']) for d in ('iemocap','meld')]==[(.0005,100,32),(.0003,50,32)]
    attention=plan['attention_prerequisite']
    assert re.fullmatch('[0-9a-f]{64}',attention['sha256'] or ''), 'attention replay prerequisite SHA not locked'
    attention_path=Path(attention['path']);attention_raw=attention_path.read_bytes()
    assert hashlib.sha256(attention_raw).hexdigest()==attention['sha256']
    attention_proof=json.loads(attention_raw);validate_attention_prerequisite(attention_proof)
    attention_summary=Path(attention_proof['summary_path'])
    assert attention_summary.resolve()==(root/'diagnostics/attention_distance_summary.json').resolve()
    if state_path.exists():raise FileExistsError('existing state; inspect before resubmitting')
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    assert hashlib.sha256(Path(plan['raw_reference_snapshot']).read_bytes()).hexdigest()==plan['raw_reference_sha256']
    assert (code/'dialogue_mixer/causal_conv.py').is_file()
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__).resolve(),REFERENCE_PATH,Path(plan['raw_reference_snapshot']),attention_path,attention_summary]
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
