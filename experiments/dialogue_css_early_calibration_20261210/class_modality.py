"""Class-by-modality fixed-checkpoint input interventions; no training or reselection."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

INPUTS = ('tav','ta','tv','av','t','a','v')
SEEDS = (0,1,42)
COMPARISONS = (('tav','ta'),('tav','tv'),('tav','av'),('ta','t'),('ta','a'),
               ('tv','t'),('tv','v'),('av','a'),('av','v'),('tav','t'))
EVALUATION_COMMIT = 'ed4ccf7eed7bd518123c767904628ce452b6c854'
FROZEN_CODE = '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210/code'
PYTHON = '/data2/yb/reproduction_envs/s0/bin/python'
REMOTE_ROOT = '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ClassModality_20261210'
REUSE_ROOT = '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExitAdapterInputs_20261210/runs'
RUN_ROOTS = {'F1_linear':'/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExtendedAxes_20261210',
             'T3a':'/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210'}
REFERENCE_SHA256 = 'e67633e12236b9e7cc607cdd4092e9b9a39c352fcab748a3915170522e308b3f'
PINNED_MODEL_SHA256 = {'__init__.py': '58a1519b72d4d8dbf06d73873695e4755561673a5f3b5f1362cd9f34709c0117', '__main__.py': '073701da964262260a3b7792670ea18892804f653904d4c5d4384183fc72fd98', 'data.py': 'beafb88ff6453f33987773aed436463d7ce3f028a54e5231ac7e49bcb21aec5d', 'loss.py': '49c802cfa6c17fecdd87a1c11d3fb5b6f563245ef491086f0bfaa9e7bf5b214f', 'model.py': 'f4ea48dca31c681904359b2e30eddf9f0448ca368040326dd018a492860f69ba', 'normalization.py': '73de73790c69f6f8abbb53b1f23c7230b91e940465dcf4b11b10e861ae960b21', 'temporal_specialization.py': '0ffaba032691093200b2513b54a14ec6c880b2fff227a906c911172ae89f17ed', 'train.py': 'a37d909389fac92c528cc8d04184908a68007f086ab301a797f09183d9ff4d46'}
PINNED_REUSE_SHA256 = {'meld_F1_linear_seed1': '11ac19d870d81b620283722394b4b6d2dfc1c09a8bef99de6b34c33f2bf6da2a', 'meld_T3a_seed0': 'dc4464175c97ae1d2aa6576a79120c9ff86d1620eed0d80ded62048ddd54ef6c', 'meld_F1_linear_seed0': '5dfe728bbee25ccd7bb7c1bb118772fd4768f3b2252d022fa44ad8c36434c743', 'meld_F1_linear_seed42': '1ddedd2739a18dd4842265dfe994dce557bbda7f09c07ae97a77d3d9f211e5a6', 'meld_T3a_seed1': '704c408943c13f30b57abea561767e99447184932fd76afe518d66fa6a01be54', 'meld_T3a_seed42': 'dba56c423584fa30fb0035d9056922f7d6e3b8ddd6b551315a493413f2a4e6e8'}
_REFERENCE = None


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def get_reference(path=None):
    global _REFERENCE
    if _REFERENCE is None:
        if path is None:
            local=Path(__file__).with_name('input_reference.py')
            path=local if local.is_file() else Path(__file__).resolve().parents[1]/'dialogue_css_exit_adapter_20261210/input_diagnostics.py'
        path=Path(path).resolve()
        if sha256(path)!=REFERENCE_SHA256:raise ValueError('pinned input-reference helper changed')
        spec=importlib.util.spec_from_file_location('class_modality_reference',path)
        _REFERENCE=importlib.util.module_from_spec(spec);spec.loader.exec_module(_REFERENCE)
        _REFERENCE.__reference_path__=str(path)
    return _REFERENCE


def make_jobs():
    return [dict(id=f'{dataset}_{variant}_seed{seed}',dataset=dataset,variant=variant,seed=seed,
                 run=f'{root}/runs/{dataset}_{variant}_seed{seed}',
                 fresh_inputs=list(INPUTS) if dataset=='iemocap' else ['av','a','v'],
                 reused_inputs=[] if dataset=='iemocap' else ['tav','ta','tv','t'])
            for variant,root in RUN_ROOTS.items() for seed in SEEDS for dataset in ('iemocap','meld')]


def remove_modalities(batch,keep):
    import torch
    if keep not in INPUTS:raise ValueError('expected one of seven planned nonempty input combinations')
    result=dict(batch)
    if 'physical_available' in result:result['physical_available']=result['physical_available'].clone()
    for i,modality in enumerate('tav'):
        if modality not in keep:
            result[modality]=torch.zeros_like(batch[modality])
            if 'physical_available' in result:result['physical_available'][...,i]=False
    return result


def classification_metrics(labels,predictions,names):
    return get_reference().classification_metrics(labels,predictions,names)


def validate_reused(payload,job,checkpoint_sha,model_config,data_sha):
    valid=(job['dataset']=='meld' and payload['state']=='completed'
           and payload['job']['id']==job['id'] and payload['job']['variant']==job['variant']
           and payload['job']['seed']==job['seed'] and payload['job']['run']==job['run']
           and payload['checkpoint']['sha256']==checkpoint_sha
           and payload['training']['model']==model_config and payload['data']['sha256']==data_sha
           and payload['evaluation']['source_commit']==EVALUATION_COMMIT
           and payload['evaluation']['source_sha256']==PINNED_MODEL_SHA256
           and payload['evaluation']['script_sha256']==REFERENCE_SHA256
           and all(payload['tav_replay'].get(k) is True for k in ('predictions_exact','labels_exact','metrics_exact'))
           and set(payload['results'])==set(job['reused_inputs']))
    if not valid:raise ValueError('reused predictions are not bound to the expected checkpoint, source, data and exact replay')


def paired_effect(larger,smaller,names,large_input,small_input):
    if (larger['labels']!=smaller['labels'] or not set(small_input)<set(large_input)
            or large_input not in INPUTS or small_input not in INPUTS):
        raise ValueError('paired comparisons require identical utterance labels and a strict input subset')
    labels,after,before=larger['labels'],larger['predictions'],smaller['predictions']
    if not labels or len(labels)!=len(after) or len(labels)!=len(before):raise ValueError('unaligned paired predictions')
    added=''.join(m for m in 'tav' if m in set(large_input)-set(small_input))
    rows=[]
    for i,name in enumerate(names):
        indices=[k for k,y in enumerate(labels) if y==i]
        corrected=[k for k in indices if before[k]!=i and after[k]==i]
        harmed=[k for k in indices if before[k]==i and after[k]!=i]
        a,b=larger['metrics']['per_class'][i],smaller['metrics']['per_class'][i]
        rows.append(dict(index=i,name=name,support=len(indices),corrected=len(corrected),harmed=len(harmed),
                         net_correct=len(corrected)-len(harmed),
                         correct_smaller=sum(before[k]==i for k in indices),correct_larger=sum(after[k]==i for k in indices),
                         corrected_utterance_indices=corrected,harmed_utterance_indices=harmed,
                         **{key+'_pp':100*(a[key]-b[key]) for key in ('precision','recall','f1')}))
    corrected=sum(r['corrected'] for r in rows);harmed=sum(r['harmed'] for r in rows)
    net=sum(a==y for a,y in zip(after,labels))-sum(b==y for b,y in zip(before,labels))
    assert net==corrected-harmed==sum(r['net_correct'] for r in rows)
    return dict(comparison=f'{large_input}-{small_input}',larger=large_input,smaller=small_input,
                added_modality=added,kind='single' if len(added)==1 else 'joint',
                corrected=corrected,harmed=harmed,net_correct=net,per_class=rows,
                **{key+'_pp':100*(larger['metrics'][key]-smaller['metrics'][key])
                   for key in ('weighted_f1','accuracy','macro_f1')})


def stats(values):
    return dict(mean=statistics.mean(values),sd=statistics.stdev(values))


def summarize(payloads):
    expected={j['id'] for j in make_jobs()}
    if len(payloads)!=12 or {p['job']['id'] for p in payloads}!=expected:raise ValueError('all twelve checkpoint jobs are required')
    rows=[];effects=[]
    for p in payloads:
        if set(p['results'])!=set(INPUTS):raise ValueError('all seven conditions are required')
        job=p['job'];names=p['classes']
        for keep in INPUTS:
            result=p['results'][keep]
            rows.append(dict(dataset=job['dataset'],variant=job['variant'],seed=job['seed'],input=keep,
                             origin=result['origin'],**result['metrics']))
        for large,small in COMPARISONS:
            effects.append(dict(dataset=job['dataset'],variant=job['variant'],seed=job['seed'],
                                **paired_effect(p['results'][large],p['results'][small],names,large,small)))
    index={(r['dataset'],r['variant'],r['seed'],r['input']):r for r in rows}
    if len(index)!=84:raise ValueError('duplicate condition')
    groups=[];marginal_groups=[]
    for dataset in ('iemocap','meld'):
        for variant in RUN_ROOTS:
            for keep in INPUTS:
                members=[index[(dataset,variant,seed,keep)] for seed in SEEDS];names=[r['name'] for r in members[0]['per_class']]
                groups.append(dict(dataset=dataset,variant=variant,input=keep,n=3,
                    **{key:stats([r[key] for r in members]) for key in ('weighted_f1','accuracy','macro_f1')},
                    per_class=[dict(index=i,name=name,**{key:stats([r['per_class'][i][key] for r in members])
                        for key in ('precision','recall','f1','support','predicted_count')}) for i,name in enumerate(names)]))
            for large,small in COMPARISONS:
                comparison=f'{large}-{small}';members=[next(e for e in effects if e['dataset']==dataset and e['variant']==variant and e['seed']==seed and e['comparison']==comparison) for seed in SEEDS]
                names=[r['name'] for r in members[0]['per_class']]
                marginal_groups.append(dict(dataset=dataset,variant=variant,comparison=comparison,n=3,
                    kind=members[0]['kind'],added_modality=members[0]['added_modality'],
                    **{key:stats([r[key] for r in members]) for key in ('weighted_f1_pp','accuracy_pp','macro_f1_pp','corrected','harmed','net_correct')},
                    per_class=[dict(index=i,name=name,**{key:stats([r['per_class'][i][key] for r in members])
                        for key in ('precision_pp','recall_pp','f1_pp','corrected','harmed','net_correct')}) for i,name in enumerate(names)]))
    counts=dict(total=len(rows),fresh=sum(r['origin']=='fresh' for r in rows),reused=sum(r['origin']=='reused' for r in rows))
    if counts!=dict(total=84,fresh=60,reused=24):raise ValueError('fresh/reused condition counts differ from the declared plan')
    return dict(runs=rows,groups=groups,marginal_effects=effects,marginal_groups=marginal_groups,conditions=counts,
                seeds=list(SEEDS),standard_deviation='sample SD ddof=1',
                interpretation='Whole-dialogue fixed-checkpoint inference removal sensitivity. Not separately trained unimodal models or proof of causal training mechanisms/complementarity.')


def state_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_job(job,code,output,reference):
    started=utc();timer=time.monotonic();code=Path(code).resolve();output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True);ref=get_reference(reference)
    assert (code.parent/'source_commit.txt').read_text().strip()==EVALUATION_COMMIT
    source={p.name:sha256(p) for p in sorted((code/'dialogue_mixer').glob('*.py'))}
    assert source==PINNED_MODEL_SHA256,'frozen evaluation source differs'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.path.insert(0,str(code))
    import numpy as np
    import sklearn
    import torch
    from torch.utils.data import DataLoader
    from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
    from dialogue_mixer.model import DialogueMMMixer,MixerConfig
    from dialogue_mixer.train import move_batch
    import dialogue_mixer.model as imported_model
    assert Path(imported_model.__file__).resolve().parent==(code/'dialogue_mixer').resolve()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run=Path(job['run']);cfg=json.loads((run/'config.json').read_text())
    selected=json.loads((run/'best_test_metrics.json').read_text());recorded=json.loads((run/'best_test_predictions.json').read_text())
    verification=json.loads((run/'verification.json').read_text());checkpoint=run/'best_test.pt';checkpoint_sha=sha256(checkpoint)
    assert verification['state']=='verified' and verification['fresh_prediction_replay_exact'] and verification['checkpoint_sha256']==checkpoint_sha
    assert cfg['model']['dataset']==job['dataset'] and cfg['training']['seed']==job['seed'] and cfg['selection']=='strict_peak_test_wf1'
    assert cfg.get('normalization') is None and not cfg['model'].get('input_power',False)
    assert sha256(cfg['training']['pickle'])==cfg['pickle_sha256']
    saved=torch.load(checkpoint,map_location='cpu');assert saved['epoch']==selected['epoch']
    model=DialogueMMMixer(MixerConfig(**cfg['model']));model.load_state_dict(saved['model'],strict=True);model.eval()
    before=state_hash(model)
    data=CSSDialogueDataset(cfg['training']['pickle'],job['dataset'],'test',dialogue_ids=cfg['training']['test_ids'])
    assert data.dialogue_ids==cfg['test_dialogue_ids']
    assert len(data.dialogue_ids)==(31 if job['dataset']=='iemocap' else 280)
    names=list(cfg['classes']);expected_labels=[int(y) for dialogue in data.dialogue_ids for y in data.labels[dialogue]]
    utterances=[dict(dialogue_id=dialogue,position=i,utterance_id=str(uid)) for dialogue in data.dialogue_ids for i,uid in enumerate(data.ids[dialogue])]
    assert len(expected_labels)==len(utterances)==(1623 if job['dataset']=='iemocap' else 2610)
    results={};reuse=None;proof=None
    if job['reused_inputs']:
        path=Path(REUSE_ROOT)/job['id']/'result.json';digest=sha256(path)
        assert digest==PINNED_REUSE_SHA256[job['id']],'reused result file changed'
        reuse=json.loads(path.read_text());validate_reused(reuse,job,checkpoint_sha,cfg['model'],cfg['pickle_sha256'])
        for keep in job['reused_inputs']:
            item=reuse['results'][keep];assert item['labels']==expected_labels
            results[keep]=dict(item,origin='reused',provenance=dict(path=str(path),sha256=digest,condition=keep))
        proof=dict(reuse['tav_replay'],origin='reused',source_path=str(path),source_sha256=digest)
    loader=DataLoader(data,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=collate_dialogues)
    with torch.no_grad():
        for keep in job['fresh_inputs']:
            labels=[];predictions=[]
            for batch in loader:
                batch=remove_modalities(move_batch(batch,torch.device('cpu')),keep);value=model(batch);valid=batch['umask'].bool()
                for i,m in enumerate('tav'):
                    if m not in keep:
                        assert not batch[m].any()
                        if 'physical_available' in batch:assert not batch['physical_available'][...,i].any()
                        assert not value['physical_available'][...,i].any() and not torch.count_nonzero(value['hidden'][...,i,:])
                        assert not torch.count_nonzero(value['routes'][...,i,:]) and not torch.count_nonzero(value['routes'][...,:,i])
                        assert not torch.count_nonzero(value['fused'].reshape(*valid.shape,3,cfg['model']['dim'])[...,i,:])
                labels.extend(batch['labels'][valid].cpu().tolist());predictions.extend(value['logits'].argmax(-1)[valid].cpu().tolist())
            assert labels==expected_labels
            metrics=classification_metrics(labels,predictions,names)
            if keep=='tav':proof=dict(ref.verify_tav_replay(metrics,labels,predictions,selected,recorded),origin='fresh')
            results[keep]=dict(metrics=metrics,labels=labels,predictions=predictions,origin='fresh')
    assert proof and proof['predictions_exact'] and proof['metrics_exact'] and set(results)==set(INPUTS)
    after=state_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
    payload=dict(state='completed',job=job,classes=names,results=results,utterances=utterances,tav_replay=proof,
                 checkpoint=dict(path=str(checkpoint),sha256=checkpoint_sha,selected_epoch=selected['epoch']),
                 model_state=dict(before_sha256=before,after_sha256=after,unchanged=True,no_parameter_gradients=True),
                 evaluation=dict(code=str(code),source_commit=EVALUATION_COMMIT,source_sha256=source,
                     script_sha256=sha256(__file__),reference_helper=dict(path=ref.__reference_path__,sha256=REFERENCE_SHA256),
                     device='cpu',pid=os.getpid(),parent_pid=os.getppid(),started_at=started,finished_at=utc(),elapsed_seconds=time.monotonic()-timer,
                     command=sys.argv,environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                     torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                     torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads()),
                 training=dict(source_commit=cfg['source_commit'],source_sha256=cfg['source_sha256'],model=cfg['model'],config_sha256=sha256(run/'config.json')),
                 data=dict(path=cfg['training']['pickle'],sha256=cfg['pickle_sha256'],test_dialogue_ids=cfg['test_dialogue_ids'],normalization=None),
                 reused_source=None if reuse is None else dict(path=str(Path(REUSE_ROOT)/job['id']/'result.json'),sha256=PINNED_REUSE_SHA256[job['id']]))
    write_json(output/'result.json',payload);write_json(output/'status.json',dict(state='completed',fresh_conditions=len(job['fresh_inputs']),reused_conditions=len(job['reused_inputs']),total_conditions=7,tav_replay_exact=True))
    print(json.dumps(dict(job=job['id'],state='completed',fresh=len(job['fresh_inputs']),reused=len(job['reused_inputs']),elapsed_seconds=payload['evaluation']['elapsed_seconds'])),flush=True)


def controller(root,code,reference,workers):
    root=Path(root);state_path=root/'state.json'
    if workers not in (1,2):raise ValueError('one or two single-thread CPU workers only')
    if state_path.exists():raise FileExistsError(state_path)
    ref=get_reference(reference);(root/'runs').mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    jobs=[dict(j,state='queued') for j in make_jobs()]
    frozen=dict(script=sha256(__file__),reference=sha256(ref.__reference_path__),model={p.name:sha256(p) for p in sorted((Path(code)/'dialogue_mixer').glob('*.py'))})
    assert frozen['model']==PINNED_MODEL_SHA256
    state=dict(state='running',started_at=utc(),controller_pid=os.getpid(),command=sys.argv,code=code,
               workers=workers,device='cpu',source_sha256=frozen,jobs=jobs,planned_conditions=dict(total=84,fresh=60,reused=24),
               concurrency_note='one class-modality worker plus one separate logits-cache worker; both CPU, intra/inter-op=1')
    write_json(state_path,state);children={};environment=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    while True:
        assert sha256(__file__)==frozen['script'] and sha256(ref.__reference_path__)==frozen['reference']
        assert {p.name:sha256(p) for p in sorted((Path(code)/'dialogue_mixer').glob('*.py'))}==frozen['model']
        for name,child in list(children.items()):
            status=child.poll()
            if status is None:continue
            j=next(j for j in jobs if j['id']==name);j.update(state='completed' if status==0 else 'failed',returncode=status,finished_at=utc())
            if status==0:
                p=json.loads((root/'runs'/name/'result.json').read_text());assert len(p['results'])==7 and p['tav_replay']['predictions_exact'] and p['model_state']['unchanged']
            children.pop(name)
        failed=any(j['state']=='failed' for j in jobs)
        if failed:
            for j in jobs:
                if j['state']=='queued':j.update(state='blocked',reason='fixed replay/provenance failed; inspect before retry')
        while not failed and len(children)<workers:
            j=next((j for j in jobs if j['state']=='queued'),None)
            if j is None:break
            output=root/'runs'/j['id'];command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--job-id',j['id'],'--code',code,'--reference',ref.__reference_path__,'--output',str(output)]
            with (root/'logs'/f"{j['id']}.log").open('x') as log:child=subprocess.Popen(command,cwd=code,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            j.update(state='running',pid=child.pid,command=command,started_at=utc(),environment={k:environment[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')});children[j['id']]=child
        if not children and all(j['state'] in ('completed','failed','blocked') for j in jobs):
            state.update(state='completed' if not failed else 'failed',finished_at=utc());write_json(state_path,state);return 0 if not failed else 1
        write_json(state_path,state);time.sleep(1)


def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def collect(root,output):
    script="""import json
from pathlib import Path
r=Path(ROOT);state=json.loads((r/'state.json').read_text());assert state['state']=='completed'
payloads=[json.loads((r/'runs'/j['id']/'result.json').read_text()) for j in state['jobs']]
print(json.dumps({'state':state,'payloads':payloads}))
""".replace('ROOT',repr(root))
    raw=subprocess.check_output(['ssh','biggpu',PYTHON,'-'],input=script,text=True);payload=json.loads(raw)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for p in payload['payloads']:write_json(output/'runs'/p['job']['id']/'result.json',p)
    write_json(output/'controller_state.json',payload['state']);summary=summarize(payload['payloads']);write_json(output/'summary.json',summary)
    overall=[];classes=[];marginal=[]
    for r in summary['runs']:
        identity={k:r[k] for k in ('dataset','variant','seed','input','origin')}
        overall.append(dict(identity,**{k:r[k] for k in ('weighted_f1','accuracy','macro_f1','test_samples')}))
        for c in r['per_class']:classes.append(dict(identity,**c))
    for e in summary['marginal_effects']:
        identity={k:e[k] for k in ('dataset','variant','seed','comparison','kind','added_modality')}
        for c in e['per_class']:marginal.append(dict(identity,**{k:v for k,v in c.items() if not k.endswith('_indices')}))
    write_csv(output/'overall_metrics.csv',overall);write_csv(output/'per_class_metrics.csv',classes);write_csv(output/'class_marginal_effects.csv',marginal)
    lines=['# 类别×模态固定checkpoint输入干预','',
           'F1-linear/T3a，IEMOCAP/MELD，seeds0/1/42，七种非空输入TAV/TA/TV/AV/T/A/V，共84条件。MELD已有24条件按原结果文件SHA引用，没有重新forward；新计算IEMOCAP42与MELD18，共60条件。保持原始best_test checkpoint，不训练或重新选epoch。','',
           '输入删除作用于整段对话，raw vector置零；显式physical mask同步置false，M行列、hidden和concat块置零有运行断言。它描述固定全模态模型的输入删除敏感性，不等于独立单模态训练成绩，不作为训练因果、梯度干扰或互补机制的证明。','',
           '## 每个种子的总体分数','',
           '| 数据集 | 模型 | seed | 输入 | 来源 | WF1 (%) | ACC (%) | Macro F1 (%) |','|---|---|---:|---|---|---:|---:|---:|']
    for r in summary['runs']:lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {r['input']} | {r['origin']} | {r['weighted_f1']*100:.4f} | {r['accuracy']*100:.4f} | {r['macro_f1']*100:.4f} |")
    lines+=['','## 每类的模态加入边际效应','',
            'summary.json包含每个checkpoint的10组配对：9种单模态加入，另有TAV−T作为A/V联合加入（joint）。同一真实类别内，corrected=删模态时错误→加入后正确，harmed=原正确→加入后错误，net_correct=corrected−harmed。完整utterance indices与同一job内utterances列表对齐；不按平均分掩盖类级取舍。','',
            'overall_metrics.csv为84个总体条件；per_class_metrics.csv给全部6/7类precision/recall/F1/support、预测计数和TP/FP/FN；class_marginal_effects.csv给每类P/R/F1变化及corrected/harmed/net。混淆矩阵和逐句预测保存在runs；summary同时保留未四舍五入配对值、三种子均值与样本SD(ddof1)。','',
            '## TAV−T：A/V联合加入的类级取舍','',
            '| 数据集 | 模型 | seed | 真实类别 | corrected | harmed | net_correct | ΔP (pp) | ΔR (pp) | ΔF1 (pp) |',
            '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for e in summary['marginal_effects']:
        if e['comparison']!='tav-t':continue
        for c in e['per_class']:lines.append(f"| {e['dataset']} | {e['variant']} | {e['seed']} | {c['name']} | {c['corrected']} | {c['harmed']} | {c['net_correct']} | {c['precision_pp']:+.4f} | {c['recall_pp']:+.4f} | {c['f1_pp']:+.4f} |")
    lines+=['','全部新旧来源文件、checkpoint和.py源码SHA、时间、CPU线程/设备、模型权重未变化证明均在各job JSON及controller_state.json中。TAV对IEMOCAP6个新forward与MELD6个引用的既有证明均要求精确重放。']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(state='completed',conditions=summary['conditions'],checkpoint_jobs=len(payload['payloads']),class_rows=len(classes),class_effect_rows=len(marginal))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('controller','worker','collect'))
    p.add_argument('--root',default=REMOTE_ROOT);p.add_argument('--code',default=FROZEN_CODE);p.add_argument('--reference')
    p.add_argument('--output');p.add_argument('--job-id');p.add_argument('--workers',type=int,default=1);args=p.parse_args()
    if args.action=='controller':return controller(args.root,args.code,args.reference,args.workers)
    if args.action=='collect':return collect(args.root,args.output or 'results/dialogue_css_class_modality_20261210')
    job=next(j for j in make_jobs() if j['id']==args.job_id)
    try:return run_job(job,args.code,args.output,args.reference)
    except Exception as error:
        if args.output:write_json(Path(args.output)/'failure.json',dict(state='failed',type=type(error).__name__,error=str(error),time=utc(),pid=os.getpid(),command=sys.argv))
        raise


if __name__=='__main__':raise SystemExit(main())
