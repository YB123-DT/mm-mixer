"""Run audio-Z, mild power weights and modality FFN controls in verified stages."""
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


def expected_class_weights(counts,power):
    if power is None:return None
    assert math.isfinite(power) and power>=0 and all(n>0 for n in counts)
    raw=[n**(-power) for n in counts];mean=sum(raw)/len(raw)
    return [x/mean for x in raw]


def weight_statistics(counts,weights,power):
    return dict(class_counts=list(counts),vector=weights,power=power,
                arithmetic_mean=None if weights is None else sum(weights)/len(weights),
                max_min_ratio=1. if weights is None else max(weights)/min(weights))


def validate_normalization_manifest(plan,manifest,check_files=True):
    assert manifest['state']=='verified' and manifest['source_commit']==plan['normalization_source_commit']
    assert set(manifest['datasets'])=={'iemocap','meld'} and manifest['test_statistics_used'] is False
    assert manifest['fit_ids_file_sha256']==plan['normalization_fit_ids_file_sha256']
    for dataset,record in manifest['datasets'].items():
        expected=plan['datasets'][dataset]
        for key,value in dict(path=expected['normalization_original_path'],dataset=dataset,sha256=expected['normalization_sha256'],
                              feature_sha256=expected['pickle_sha256'],fit_ids_sha256=expected['normalization_fit_ids_sha256'],
                              fit_dialogues=expected['normalization_fit_dialogues'],fit_utterances=expected['normalization_fit_utterances'],
                              fit_scope=expected['normalization_fit_scope'],epsilon=1e-6,missing_threshold=1e-6).items():
            assert record[key]==value, f'reused normalization mismatch {dataset}:{key}'
        assert record['counts']==expected['normalization_counts']
        if check_files:
            path=Path(expected['normalization_path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
            stats=json.loads(path.read_text());assert stats['dataset']==dataset and stats['feature_sha256']==record['feature_sha256']
            assert stats['fit_ids_sha256']==fit_ids_digest(stats['fit_dialogue_ids'])==record['fit_ids_sha256']
            assert len(stats['fit_dialogue_ids'])==record['fit_dialogues'] and stats['input_dims']==expected['input_dims']
            assert {m:stats['modalities'][m]['count'] for m in 'tav'}==record['counts']
    if check_files:
        assert hashlib.sha256(Path(plan['normalization_manifest']).read_bytes()).hexdigest()==plan['normalization_manifest_sha256']
        assert hashlib.sha256(Path(plan['normalization_fit_ids_file']).read_bytes()).hexdigest()==manifest['fit_ids_file_sha256']


def make_jobs(plan,normalization_manifest=None):
    records={} if normalization_manifest is None else normalization_manifest['datasets'];jobs=[]
    for variant,spec in plan['variants'].items():
        for seed in plan['seeds']:
            for dataset in ('iemocap','meld'):
                record=records.get(dataset,{});normalized=bool(spec['normalization_modalities'])
                job=dict(id=f'{dataset}_{variant}_seed{seed}',dataset=dataset,variant=variant,seed=seed,state='queued',dim=plan['dim'],**spec,**plan['datasets'][dataset])
                job.update(normalization_stats=job['normalization_path'] if normalized else None,
                           normalization_sha256=record.get('sha256',job['normalization_sha256']) if normalized else None,
                           normalization_counts=record.get('counts',job['normalization_counts']) if normalized else None)
                jobs.append(job)
    return jobs


def build_command(plan,job,output):
    command=_reference.build_command(plan,job,output)
    command.remove('--no-class-weight')
    command.append('--class-weight' if job['class_weight'] else '--no-class-weight')
    if job['class_weight']:command.extend(['--class-weight-power',str(job['class_weight_power'])])
    command.extend(['--ffn-sharing',job['ffn_sharing']])
    return command


def validate_result(plan,job,result,cfg):
    assert result.get('class_weight_verified') is True
    assert cfg['model']['ffn_sharing']==cfg['training']['ffn_sharing']==cfg['effective_ffn_sharing']==job['ffn_sharing']
    assert cfg['training']['class_weight']==job['class_weight']
    assert cfg['training'].get('class_weight_power')==cfg.get('class_weight_power')==job['class_weight_power']
    if job['class_weight']:
        assert cfg['class_weight_policy']=='train_power_mean_one'
        weights=cfg['class_weights'];expected=expected_class_weights(job['train_class_counts'],job['class_weight_power'])
        assert len(weights)==len(expected) and all(math.isfinite(w) and w>0 for w in weights)
        assert all(math.isclose(a,b,rel_tol=2e-6,abs_tol=1e-7) for a,b in zip(weights,expected)), 'class-power vector mismatch'
        assert math.isclose(sum(weights)/len(weights),1.,rel_tol=2e-6)
    else:assert cfg['class_weights'] is None and cfg['class_weight_policy']=='none'
    if cfg['class_weights'] is None:
        assert cfg['class_weight_ratio'] is None
    else:
        expected_ratio=max(cfg['class_weights'])/min(cfg['class_weights'])
        assert math.isclose(cfg['class_weight_ratio'],expected_ratio,rel_tol=2e-6,abs_tol=1e-7), 'class-weight ratio mismatch'
    # Project only the independently checked new policy fields into the older
    # verifier's interface, reusing its exact data, mask, head and replay checks.
    legacy=dict(cfg,model={k:v for k,v in cfg['model'].items() if k!='ffn_sharing'},
                training=dict(cfg['training'],class_weight=False),class_weights=None,class_weight_policy='none')
    _reference.validate_result(plan,job,result,legacy)
    delta=0
    if job['ffn_sharing']=='modality':delta+=plan['ffn_parameter_delta']
    if job['temporal_sharing']=='full':delta+=plan['full_temporal_parameter_delta']
    assert cfg['parameter_count']==job['reference_parameter_count']+delta, 'unexpected architecture parameter count'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',required=True)
    plan_path=Path(parser.parse_args().plan).resolve();plan=json.loads(plan_path.read_text())
    root,code=Path(plan['root']),Path(plan['code_root']);verifier=root/'pipeline/verify_result.py';state_path=root/'state.json'
    assert plan['protocol']=='f1linear_audio_power_ffn_three_seed_controls' and plan['server']=='biggpu'
    assert plan['seeds']==[0,1,42] and plan['selection']=='test' and plan['fixed']==FIXED
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY and 4 not in HEALTHY
    assert list(plan['variants'])==['ZA','W015','W025','T3a','T3b']
    for name,stage,norm,power,ffn,temporal in [('ZA',0,'a',None,'shared','shared'),('W015',1,'a',.15,'shared','shared'),
                                            ('W025',1,'a',.25,'shared','shared'),('T3a',2,'',None,'modality','shared'),('T3b',2,'',None,'modality','full')]:
        assert plan['variants'][name]==dict(stage=stage,fusion_mode='concat',classifier_head='linear',static_groups=1,
            temporal_sharing=temporal,normalization_modalities=norm,ffn_sharing=ffn,class_weight=power is not None,class_weight_power=power)
    assert plan['dim']==256 and plan['temporal_modalities']=='tav'
    assert plan['queue_reference_sha256']==REFERENCE_SHA256 and Path(plan['queue_reference_path']).resolve()==REFERENCE_PATH.resolve()
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'],plan['launch_stagger_seconds'])==(3,4,5)
    assert plan['minimum_free_mib']>=8000 and plan['max_external_utilization']==90
    assert [(plan['datasets'][d]['lr'],plan['datasets'][d]['epochs'],plan['datasets'][d]['batch_size']) for d in ('iemocap','meld')]==[(.0005,100,32),(.0003,50,32)]
    if state_path.exists():raise FileExistsError('existing state; inspect before resubmitting')
    manifest_path=Path(plan['normalization_manifest']);manifest=json.loads(manifest_path.read_text())
    validate_normalization_manifest(plan,manifest)
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    assert hashlib.sha256(Path(plan['raw_reference_snapshot']).read_bytes()).hexdigest()==plan['raw_reference_sha256']
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__).resolve(),REFERENCE_PATH,
           manifest_path,Path(plan['normalization_fit_ids_file']),Path(plan['raw_reference_snapshot']),
           *(Path(v['normalization_path']) for v in plan['datasets'].values())]
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen=hashes();jobs=make_jobs(plan,manifest);assert len(jobs)==len({j['id'] for j in jobs})==30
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
