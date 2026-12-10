"""Run fixed fusion/normalization, signed-group and temporal-specialization stages."""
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
NEW_MODEL_KEYS=('fusion_mode','classifier_head','static_groups','temporal_sharing')


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def fit_ids_digest(ids):
    return ids_digest(sorted(ids))


def ready_jobs(jobs):
    pending=[]
    for stage in sorted({j['stage'] for j in jobs}):
        earlier=[j for j in jobs if j['stage']<stage]
        if all(j['state']=='completed' for j in earlier):
            pending.extend(j for j in jobs if j['stage']==stage and j['state']=='queued')
        if any(j['state']!='completed' for j in jobs if j['stage']==stage):break
    return pending


def block_dependent_jobs(jobs):
    blocked=0
    for stage in sorted({j['stage'] for j in jobs}):
        earlier=[j for j in jobs if j['stage']<stage]
        if earlier and all(j['state'] in TERMINAL for j in earlier) and any(j['state']!='completed' for j in earlier):
            for j in jobs:
                if j['stage']==stage and j['state']=='queued':
                    j.update(state='blocked',failure='an earlier stage failed; dependent variant not launched');blocked+=1
    return blocked


def validate_normalization_manifest(plan,manifest,check_files=True):
    assert manifest['state']=='verified' and set(manifest['datasets'])=={'iemocap','meld'}
    for dataset,record in manifest['datasets'].items():
        expected=plan['datasets'][dataset]
        for key,value in dict(path=expected['normalization_path'],dataset=dataset,feature_sha256=expected['pickle_sha256'],
                              fit_ids_sha256=expected['normalization_fit_ids_sha256'],fit_dialogues=expected['normalization_fit_dialogues'],
                              fit_utterances=expected['normalization_fit_utterances'],fit_scope=expected['normalization_fit_scope'],
                              epsilon=1e-6,missing_threshold=1e-6).items():
            assert record[key]==value, f'normalization manifest mismatch {dataset}:{key}'
        assert re.fullmatch('[0-9a-f]{64}',record['sha256'])
        assert set(record['counts'])==set('tav') and all(isinstance(v,int) and 0<=v<=record['fit_utterances'] for v in record['counts'].values())
        if check_files:
            path=Path(record['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
            stats=json.loads(path.read_text())
            assert stats['dataset']==dataset and stats['feature_sha256']==record['feature_sha256']
            assert stats['fit_ids_sha256']==fit_ids_digest(stats['fit_dialogue_ids'])==record['fit_ids_sha256']
            assert len(stats['fit_dialogue_ids'])==record['fit_dialogues'] and stats['input_dims']==expected['input_dims']
            assert {m:stats['modalities'][m]['count'] for m in 'tav'}==record['counts']
            assert stats['epsilon']==record['epsilon'] and stats['missing_threshold']==record['missing_threshold']


def make_jobs(plan,normalization_manifest=None):
    records={} if normalization_manifest is None else normalization_manifest['datasets']
    jobs=[]
    for variant,spec in plan['variants'].items():
        for seed in plan['seeds']:
            for dataset in ('iemocap','meld'):
                normalized=bool(spec['normalization_modalities']);record=records.get(dataset,{})
                job=dict(id=f'{dataset}_{variant}_seed{seed}',dataset=dataset,variant=variant,seed=seed,state='queued',
                         dim=plan['dim'],**dict(spec),**plan['datasets'][dataset])
                job.update(normalization_stats=job['normalization_path'] if normalized else None,
                           normalization_sha256=record.get('sha256') if normalized else None,
                           normalization_counts=record.get('counts') if normalized else None)
                jobs.append(job)
    return jobs


def build_command(plan,job,output):
    command=[plan['python'],'-u','-m','dialogue_mixer','train','--dataset',job['dataset'],'--pickle',job['pickle'],
             '--output',str(output),'--device','cuda:0','--server','biggpu','--seed',str(job['seed']),
             '--epochs',str(job['epochs']),'--batch-size',str(job['batch_size']),'--lr',str(job['lr']),'--dim',str(job['dim']),
             '--causal','--selection','test','--no-class-weight','--separate-auxiliary-mask','--auxiliary-context','projection',
             '--temporal-axis','--speaker-decoupling','--temporal-modalities','tav','--no-auxiliary-supervision',
             '--no-auxiliary-entropy','--router-entropy','none','--fusion-entropy','none','--no-dynamic-modality',
             '--modality-mixing','static','--temporal-upgrade','--route-groups','1','--modality-embedding','none']
    for key in NEW_MODEL_KEYS:command.extend(['--'+key.replace('_','-'),str(job[key])])
    if job['normalization_modalities']:
        assert re.fullmatch('[0-9a-f]{64}',job['normalization_sha256'] or '')
        command.extend(['--normalization-stats',job['normalization_stats'],'--normalization-modalities',job['normalization_modalities']])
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
    common=plan['common_model']
    expected=dict(dataset=job['dataset'],dim=256,causal=True,missing_threshold=1e-6,separate_auxiliary_mask=True,
                  auxiliary_context='projection',temporal_modalities='tav',**common['policy'],**common['structure'],
                  **dict.fromkeys(FLAGS,True),**{k:job[k] for k in NEW_MODEL_KEYS})
    expected.update(dynamic_modality=False,auxiliary_entropy=False,modality_mixing='static')
    expected.update({k:v for k,v in FIXED.items() if k in ('layers','dropout','heads','ffn_ratio','attention_dropout','modality_dropout')})
    assert cfg['model']==expected, 'effective model configuration mismatch'
    training=dict(dataset=job['dataset'],pickle=job['pickle'],seed=job['seed'],epochs=job['epochs'],batch_size=32,lr=job['lr'],
                  dim=256,selection='test',class_weight=False,causal=True,separate_auxiliary_mask=True,auxiliary_context='projection',
                  temporal_modalities='tav',**common['policy'],**common['structure'],**dict.fromkeys(FLAGS,True),**FIXED,
                  **{k:job[k] for k in NEW_MODEL_KEYS})
    training.update(dynamic_modality=False,auxiliary_entropy=False,modality_mixing='static',
                    normalization_stats=job['normalization_stats'],normalization_modalities=job['normalization_modalities'])
    assert all(cfg['training'].get(k)==v for k,v in training.items()), 'effective training configuration mismatch'
    assert cfg['effective_auxiliary_policy']==common['policy']
    assert cfg['effective_structure_policy']==common['structure'] and cfg['effective_modality_mixing']=='static'
    assert cfg['effective_fusion_policy']=={k:job[k] for k in ('fusion_mode','classifier_head')}
    assert cfg['effective_static_groups']==job['static_groups'] and cfg['effective_temporal_sharing']==job['temporal_sharing']
    assert isinstance(cfg['parameter_count'],int) and cfg['parameter_count']>0
    assert cfg['pickle_sha256']==job['pickle_sha256']
    assert cfg['selection']=='strict_peak_test_wf1' and cfg['class_weight_policy']=='none' and cfg['class_weights'] is None
    assert cfg['train_class_counts']==job['train_class_counts'] and cfg['classes']==job['classes']
    assert len(cfg['train_dialogue_ids'])==job['train_dialogues'] and len(cfg['test_dialogue_ids'])==job['test_dialogues']
    assert ids_digest(cfg['train_dialogue_ids'])==job['train_ids_sha256'] and ids_digest(cfg['test_dialogue_ids'])==job['test_ids_sha256']
    assert not set(cfg['train_dialogue_ids'])&set(cfg['test_dialogue_ids'])
    assert sum(cfg['train_class_counts'])==job['train_utterances'] and result['test_samples']==job['test_utterances']
    assert all(cfg['training'].get(k) is None for k in ('train_ids','dev_ids','test_ids'))
    norm=cfg.get('normalization')
    if job['normalization_modalities']:
        assert result.get('normalization_verified') is True
        assert norm is not None and norm['path']==job['normalization_stats'] and norm['sha256']==job['normalization_sha256']
        assert norm['modalities']==job['normalization_modalities'] and norm['dataset']==job['dataset']
        assert norm['feature_sha256']==job['pickle_sha256'] and norm['input_dims']==job['input_dims']
        assert norm['fit_ids_sha256']==fit_ids_digest(norm['fit_dialogue_ids'])==job['normalization_fit_ids_sha256']
        assert len(norm['fit_dialogue_ids'])==job['normalization_fit_dialogues']
        assert set(norm['fit_dialogue_ids'])<=set(cfg['train_dialogue_ids']) and not set(norm['fit_dialogue_ids'])&set(cfg['test_dialogue_ids'])
        assert norm['counts']==job['normalization_counts'] and norm['epsilon']==1e-6 and norm['missing_threshold']==1e-6
        assert norm['fit_scope']=='explicit_training_subset' and norm['test_statistics_used'] is False
    else:assert norm is None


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
    assert plan['protocol']=='clean_extended_axes_three_seed_controls'
    assert plan['server']=='biggpu' and plan['seeds']==[0,1,42] and plan['selection']=='test'
    assert not plan['class_weight'] and plan['separate_auxiliary_mask'] and plan['auxiliary_context']=='projection'
    assert {g['index']:g['uuid'] for g in plan['gpus']}==HEALTHY and 4 not in HEALTHY
    assert plan['dim']==256 and plan['temporal_modalities']=='tav' and plan['fixed']==FIXED
    assert (plan['max_own_per_gpu'],plan['max_total_processes_per_gpu'],plan['launch_stagger_seconds'])==(3,4,5)
    assert plan['minimum_free_mib']>=8000 and plan['max_external_utilization']==90
    assert [(plan['datasets'][d]['lr'],plan['datasets'][d]['epochs'],plan['datasets'][d]['batch_size'])
            for d in ('iemocap','meld')]==[(.0005,100,32),(.0003,50,32)]
    manifest_path=Path(plan['normalization_manifest']);manifest=json.loads(manifest_path.read_text())
    validate_normalization_manifest(plan,manifest)
    if state_path.exists():raise FileExistsError('existing state; inspect before resubmitting')
    commit=(root/'source_commit.txt').read_text().strip();assert re.fullmatch('[0-9a-f]{40}',commit)
    assert manifest['source_commit']==commit and manifest['test_statistics_used'] is False
    assert manifest['fit_ids_file']==str(Path(plan['normalization_fit_ids_file']).resolve())
    assert hashlib.sha256(Path(manifest['fit_ids_file']).read_bytes()).hexdigest()==manifest['fit_ids_file_sha256']
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in manifest['fitting_source_sha256'].items())
    files=[*(code/'dialogue_mixer').glob('*.py'),verifier,plan_path,Path(__file__).resolve(),manifest_path,
           root/'pipeline/fit_normalization.py',Path(plan['normalization_fit_ids_file']),
           *(Path(v['path']) for v in manifest['datasets'].values())]
    assert len(files)>=9 and all(p.is_file() for p in files)
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    frozen=hashes();jobs=make_jobs(plan,manifest);assert len(jobs)==len({j['id'] for j in jobs})==len(plan['variants'])*6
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
