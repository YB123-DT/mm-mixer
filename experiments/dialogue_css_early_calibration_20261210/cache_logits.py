"""Cache raw TAV logits from twelve already selected checkpoints; never fit a bias."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

COMMIT='ed4ccf7eed7bd518123c767904628ce452b6c854'
FROZEN_CODE='/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210/code'
REMOTE_ROOT='/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BiasLogits_20261210'
PYTHON='/data2/yb/reproduction_envs/s0/bin/python'
ROOTS={'F1_linear':'/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExtendedAxes_20261210',
       'T3a':'/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210'}
EXPECTED_SOURCE={'__init__.py': '58a1519b72d4d8dbf06d73873695e4755561673a5f3b5f1362cd9f34709c0117', '__main__.py': '073701da964262260a3b7792670ea18892804f653904d4c5d4384183fc72fd98', 'data.py': 'beafb88ff6453f33987773aed436463d7ce3f028a54e5231ac7e49bcb21aec5d', 'loss.py': '49c802cfa6c17fecdd87a1c11d3fb5b6f563245ef491086f0bfaa9e7bf5b214f', 'model.py': 'f4ea48dca31c681904359b2e30eddf9f0448ca368040326dd018a492860f69ba', 'normalization.py': '73de73790c69f6f8abbb53b1f23c7230b91e940465dcf4b11b10e861ae960b21', 'temporal_specialization.py': '0ffaba032691093200b2513b54a14ec6c880b2fff227a906c911172ae89f17ed', 'train.py': 'a37d909389fac92c528cc8d04184908a68007f086ab301a797f09183d9ff4d46'}


class ReplayMismatch(RuntimeError):
    pass


def utc():return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def make_jobs():
    return [dict(id=f'{dataset}_{model}_seed{seed}',dataset=dataset,model=model,seed=seed,
                 run=f'{root}/runs/{dataset}_{model}_seed{seed}')
            for dataset in ('iemocap','meld') for model,root in ROOTS.items() for seed in (0,1,42)]


def collect_logits(model,loader,utterance_ids):
    """Keep original loader order and remove padding identically for every array."""
    import numpy as np
    import torch
    if model.training:raise ValueError('cache extraction requires eval mode')
    logits=[];labels=[];dialogues=[];positions=[];utterances=[]
    with torch.no_grad():
        for batch in loader:
            value=model(batch)['logits'];valid=batch['umask'].bool()
            if value.shape[:2]!=valid.shape or not torch.isfinite(value).all():
                raise ValueError('nonfinite or unaligned logits')
            logits.append(value[valid].cpu().numpy().astype(np.float32,copy=False))
            labels.append(batch['labels'][valid].cpu().numpy().astype(np.int64,copy=False))
            for row,dialogue in enumerate(batch['dialogue_ids']):
                indices=valid[row].nonzero(as_tuple=False).flatten().tolist()
                if indices!=list(range(len(indices))) or len(utterance_ids[dialogue])!=len(indices):
                    raise ValueError('dialogue positions or source utterance IDs are not aligned')
                dialogues.extend([str(dialogue)]*len(indices));positions.extend(indices)
                utterances.extend(str(v) for v in utterance_ids[dialogue])
    if not logits:raise ValueError('cannot cache empty split')
    result=dict(logits=np.concatenate(logits),labels=np.concatenate(labels),
                dialogue_ids=np.asarray(dialogues,dtype=str),positions=np.asarray(positions,dtype=np.int64),
                utterance_ids=np.asarray(utterances,dtype=str))
    if len(set(zip(result['dialogue_ids'].tolist(),result['positions'].tolist())))!=len(result['labels']):
        raise ValueError('duplicate original dialogue-position key')
    return result


def save_cache(path,arrays,split,num_classes):
    import numpy as np
    if split not in ('train','test'):raise ValueError('only original train/test may be cached')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    n=len(arrays['labels'])
    if arrays['logits'].shape!=(n,num_classes) or arrays['logits'].dtype!=np.float32:
        raise ValueError('logits must be aligned float32[N,C]')
    if any(len(v)!=n for v in arrays.values()) or not np.isfinite(arrays['logits']).all():
        raise ValueError('unaligned or nonfinite cache')
    if arrays['labels'].dtype!=np.int64 or (arrays['labels']<0).any() or (arrays['labels']>=num_classes).any():
        raise ValueError('cache labels must be valid int64 classes')
    with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
    return dict(path=str(path.resolve()),sha256=sha256(path),bytes=path.stat().st_size,
                split=split,samples=n,num_classes=num_classes,
                class_counts=np.bincount(arrays['labels'],minlength=num_classes).tolist(),
                seen_by_checkpoint=split=='train',used_for_checkpoint_selection=split=='test',
                fit_performed=False,positions_zero_based=True)


def metrics(labels,predictions,num_classes):
    from sklearn.metrics import accuracy_score,f1_score
    return dict(weighted_f1=float(f1_score(labels,predictions,average='weighted',zero_division=0)),
                macro_f1=float(f1_score(labels,predictions,average='macro',zero_division=0)),
                accuracy=float(accuracy_score(labels,predictions)),
                class_f1=f1_score(labels,predictions,average=None,labels=list(range(num_classes)),zero_division=0).tolist())


def verify_replay(arrays,expected,recorded):
    labels=arrays['labels'].tolist();predictions=arrays['logits'].argmax(-1).tolist()
    if labels!=recorded['labels'] or predictions!=recorded['predictions']:
        raise ReplayMismatch('CPU labels/argmax differ from original checkpoint predictions; stop before proceeding')
    actual=metrics(labels,predictions,arrays['logits'].shape[1])
    for key in ('weighted_f1','macro_f1','accuracy','class_f1'):
        if actual[key]!=expected[key]:raise ReplayMismatch(f'exact checkpoint metric mismatch: {key}')
    return dict(predictions_exact=True,labels_exact=True,metrics_exact=True,
                samples=len(labels),selected_epoch=expected.get('epoch'),metrics=actual)


def validate_splits(cfg,train_ids,test_ids,counts):
    if cfg.get('normalization') is not None or cfg['training']['class_weight'] or cfg['class_weight_policy']!='none':
        raise ValueError('these caches require original raw features and no class weights')
    if train_ids!=cfg['train_dialogue_ids'] or test_ids!=cfg['test_dialogue_ids']:
        raise ValueError('split dialogue order differs from original checkpoint configuration')
    if len(set(train_ids))!=len(train_ids) or len(set(test_ids))!=len(test_ids) or set(train_ids)&set(test_ids):
        raise ValueError('original optimization and test dialogue IDs must be unique/disjoint')
    if counts!=cfg['train_class_counts']:raise ValueError('train-only class counts differ from original configuration')
    return True


def manifest(records):
    expected={j['id'] for j in make_jobs()}
    if len(records)!=len(expected) or {p['job']['id'] for p in records}!=expected:
        raise ValueError('complete unique twelve-checkpoint matrix is required')
    runs=[]
    for p in records:
        if p['state']!='completed' or not all(p['replay'][k] for k in ('predictions_exact','labels_exact','metrics_exact')):
            raise ValueError('incomplete original test replay')
        if p['cache']['test']['seen_by_checkpoint'] or any(p['cache'][s]['fit_performed'] for s in ('train','test')):
            raise ValueError('cache task does not authorize fitting')
        runs.append(dict(id=p['job']['id'],dataset=p['job']['dataset'],model=p['job']['model'],seed=p['job']['seed'],
                         classes=p['classes'],checkpoint=p['checkpoint'],cache=p['cache'],
                         metadata_path=p['metadata_path'],replay=p['replay']))
    return dict(schema_version=1,state='completed',runs=runs,bias_fitted=False,
                array_keys=dict(logits='float32[N,C]',labels='int64[N]',dialogue_ids='unicode[N]',
                                positions='int64[N], zero-based within original dialogue',utterance_ids='unicode[N]'),
                warning='Train was seen by the selected checkpoint; Test is evaluation only. Caching does not authorize calibration fitting.')


def run_job(job,code,output):
    started=utc();timer=time.monotonic();code=Path(code).resolve();output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU cache workers must have no visible GPUs')
    if (code.parent/'source_commit.txt').read_text().strip()!=COMMIT:raise ValueError('wrong frozen code commit')
    source={p.name:sha256(p) for p in sorted((code/'dialogue_mixer').glob('*.py'))}
    if source!=EXPECTED_SOURCE:raise ValueError('frozen source files differ from pinned commit')
    sys.path.insert(0,str(code))
    import numpy as np
    import sklearn
    import torch
    from torch.utils.data import DataLoader
    from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
    from dialogue_mixer.model import DialogueMMMixer,MixerConfig
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run=Path(job['run']);cfg=json.loads((run/'config.json').read_text())
    expected=json.loads((run/'best_test_metrics.json').read_text())
    recorded=json.loads((run/'best_test_predictions.json').read_text())
    if cfg['model']['dataset']!=job['dataset'] or cfg['training']['seed']!=job['seed']:raise ValueError('checkpoint job identity mismatch')
    if cfg['selection']!='strict_peak_test_wf1':raise ValueError('must reuse original selected checkpoint')
    data_sha=sha256(cfg['training']['pickle'])
    if data_sha!=cfg['pickle_sha256']:raise ValueError('CSS source feature hash mismatch')
    checkpoint=run/'best_test.pt';saved=torch.load(checkpoint,map_location='cpu')
    if saved['epoch']!=expected['epoch']:raise ValueError('checkpoint selected epoch mismatch')
    model=DialogueMMMixer(MixerConfig(**cfg['model']));model.load_state_dict(saved['model'],strict=True);model.cpu().eval()
    data={s:CSSDialogueDataset(cfg['training']['pickle'],job['dataset'],s,dialogue_ids=cfg['training'][s+'_ids'])
          for s in ('train','test')}
    counts=np.bincount(np.concatenate([item['labels'].numpy() for item in data['train']]),minlength=len(cfg['classes'])).tolist()
    validate_splits(cfg,data['train'].dialogue_ids,data['test'].dialogue_ids,counts)
    planned={'iemocap':{'train':(120,5810),'test':(31,1623)},'meld':{'train':(1152,11098),'test':(280,2610)}}[job['dataset']]
    caches={};proof=None
    # Test first: a failed exact replay never dispatches train extraction for that checkpoint.
    for split in ('test','train'):
        dataset=data[split]
        if (len(dataset),sum(len(item['labels']) for item in dataset))!=planned[split]:raise ValueError('unexpected original split sizes')
        loader=DataLoader(dataset,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=collate_dialogues)
        arrays=collect_logits(model,loader,dataset.ids)
        if split=='test':proof=verify_replay(arrays,expected,recorded)
        caches[split]=save_cache(output/(split+'.npz'),arrays,split,len(cfg['classes']))
        caches[split].update(dialogue_ids=dataset.dialogue_ids,dialogue_count=len(dataset),
                             split_role='original_optimizer_training' if split=='train' else 'evaluation_only',
                             dialogue_ids_sha256=hashlib.sha256(json.dumps(dataset.dialogue_ids,separators=(',',':')).encode()).hexdigest())
        if split=='train' and caches[split]['class_counts']!=counts:raise ValueError('saved train counts mismatch')
    metadata_path=output/'metadata.json'
    metadata=dict(state='completed',job=job,classes=cfg['classes'],cache=caches,replay=proof,bias_fitted=False,
                  metadata_path=str(metadata_path),
                  checkpoint=dict(path=str(checkpoint),sha256=sha256(checkpoint),selected_epoch=expected['epoch']),
                  original_config=cfg,config_sha256=sha256(run/'config.json'),
                  original_metrics_sha256=sha256(run/'best_test_metrics.json'),original_predictions_sha256=sha256(run/'best_test_predictions.json'),
                  data=dict(path=cfg['training']['pickle'],sha256=data_sha,raw_features=True,normalization=None),
                  execution=dict(source_commit=COMMIT,source_sha256=source,code=str(code),script_path=str(Path(__file__).resolve()),
                       script_sha256=sha256(__file__),command=sys.argv,pid=os.getpid(),parent_pid=os.getppid(),
                       started_at=started,finished_at=utc(),elapsed_seconds=time.monotonic()-timer,device='cpu',
                       environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                       torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
                       torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
    write_json(metadata_path,metadata)
    print(json.dumps(dict(job=job['id'],state='completed',test_replay_exact=True,cache_samples={k:v['samples'] for k,v in caches.items()})),flush=True)


def controller(root,code,workers):
    root=Path(root);state_path=root/'state.json'
    if state_path.exists():raise FileExistsError(state_path)
    if workers not in (1,2):raise ValueError('CPU workers must be 1 or 2')
    (root/'runs').mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    jobs=[dict(j,state='queued') for j in make_jobs()];children={}
    state=dict(state='running',jobs=jobs,workers=workers,controller_pid=os.getpid(),command=sys.argv,
               source_commit=COMMIT,script_sha256=sha256(__file__),started_at=utc(),bias_fitted=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    while True:
        for key,child in list(children.items()):
            rc=child.poll()
            if rc is None:continue
            job=next(j for j in jobs if j['id']==key)
            job.update(state='completed' if rc==0 else 'failed',returncode=rc,finished_at=utc());children.pop(key)
        failed=any(j['state']=='failed' for j in jobs)
        if failed:
            for j in jobs:
                if j['state']=='queued':j.update(state='blocked',reason='a frozen-checkpoint replay/extraction failed')
        while not failed and len(children)<workers:
            job=next((j for j in jobs if j['state']=='queued'),None)
            if job is None:break
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--job-id',job['id'],'--code',code,'--output',str(root/'runs'/job['id'])]
            with (root/'logs'/(job['id']+'.log')).open('x') as stream:
                child=subprocess.Popen(cmd,cwd=code,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            job.update(state='running',pid=child.pid,command=cmd,started_at=utc(),environment={k:env[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')});children[job['id']]=child
        if not children and all(j['state'] in ('completed','failed','blocked') for j in jobs):
            state.update(state='failed' if failed else 'completed',finished_at=utc())
            if not failed:
                records=[json.loads((root/'runs'/j['id']/'metadata.json').read_text()) for j in jobs]
                value=manifest(records);value.update(root=str(root),created_at=utc(),script_sha256=sha256(__file__))
                write_json(root/'manifest.json',value)
            write_json(state_path,state);return int(failed)
        write_json(state_path,state);time.sleep(1)


def collect(root,output):
    """Transfer metadata only: never download the NPZ bodies or checkpoints."""
    command="""import json
from pathlib import Path
r=Path(ROOT);state=json.loads((r/'state.json').read_text());assert state['state']=='completed'
print(json.dumps({'state':state,'manifest':json.loads((r/'manifest.json').read_text()),'records':[json.loads((r/'runs'/j['id']/'metadata.json').read_text()) for j in state['jobs']]}))
""".replace('ROOT',repr(root))
    value=json.loads(subprocess.check_output(['ssh','biggpu',PYTHON,'-'],input=command,text=True))
    manifest(value['records'])
    output=Path(output)
    write_json(output/'metadata_manifest.json',value['manifest']);write_json(output/'metadata_controller_state.json',value['state'])
    for row in value['records']:write_json(output/('metadata_'+row['job']['id']+'.json'),row)
    print(json.dumps(dict(state='completed',runs=len(value['records']),splits=24,bias_fitted=False,raw_arrays_downloaded=False)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('worker','controller','collect'))
    p.add_argument('--root',default=REMOTE_ROOT);p.add_argument('--code',default=FROZEN_CODE)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--output');p.add_argument('--job-id');args=p.parse_args()
    if args.action=='controller':return controller(args.root,args.code,args.workers)
    if args.action=='collect':return collect(args.root,args.output or 'results/dialogue_css_bias_logits_20261210')
    job=next(j for j in make_jobs() if j['id']==args.job_id)
    try:return run_job(job,args.code,args.output)
    except Exception as error:
        write_json(Path(args.output)/'failure.json',dict(state='failed',type=type(error).__name__,error=str(error),time=utc(),pid=os.getpid(),command=sys.argv));raise


if __name__=='__main__':raise SystemExit(main())
