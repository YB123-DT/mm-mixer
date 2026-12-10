"""Fixed MELD checkpoints: input removal at inference, with exact TAV replay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

INPUTS = ('tav', 'ta', 'tv', 't')
SEEDS = (0, 1, 42)
EVALUATION_COMMIT = 'ed4ccf7eed7bd518123c767904628ce452b6c854'
FROZEN_CODE = '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210/code'
PYTHON = '/data2/yb/reproduction_envs/s0/bin/python'
REMOTE_ROOT = '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExitAdapterInputs_20261210'
RUN_ROOTS = {'F1_linear': '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExtendedAxes_20261210',
             'T3a': '/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210'}


class ReplayMismatch(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n'); temporary.replace(path)


def make_jobs():
    return [dict(id=f'meld_{variant}_seed{seed}', variant=variant, seed=seed,
                 run=f'{root}/runs/meld_{variant}_seed{seed}')
            for variant, root in RUN_ROOTS.items() for seed in SEEDS]


def remove_modalities(batch, keep):
    import torch
    if keep not in INPUTS:
        raise ValueError('expected one of the four planned tav/ta/tv/t inputs')
    result = dict(batch)
    if 'physical_available' in result:
        result['physical_available'] = result['physical_available'].clone()
    for index, modality in enumerate('tav'):
        if modality not in keep:
            result[modality] = torch.zeros_like(batch[modality])
            if 'physical_available' in result:
                result['physical_available'][..., index] = False
    return result


def classification_metrics(labels, predictions, names):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    if not labels or len(labels) != len(predictions):
        raise ValueError('evaluation requires equally sized nonempty labels and predictions')
    indices = list(range(len(names)))
    p, r, f, support = precision_recall_fscore_support(labels, predictions, labels=indices, zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=indices)
    counts = matrix.sum(axis=0).tolist()
    return dict(weighted_f1=float(f1_score(labels, predictions, average='weighted', zero_division=0)),
                macro_f1=float(f1_score(labels, predictions, average='macro', zero_division=0)),
                accuracy=float(accuracy_score(labels, predictions)), test_samples=len(labels),
                confusion_matrix=matrix.tolist(), predicted_counts=counts,
                per_class=[dict(index=i, name=name, precision=float(p[i]), recall=float(r[i]),
                                f1=float(f[i]), support=int(support[i]), predicted_count=int(counts[i]),
                                true_positive=int(matrix[i,i]), false_positive=int(counts[i]-matrix[i,i]),
                                false_negative=int(support[i]-matrix[i,i])) for i,name in enumerate(names)])


def verify_tav_replay(actual, labels, predictions, expected, recorded):
    if labels != recorded['labels'] or predictions != recorded['predictions']:
        differences = sum(a != b for a,b in zip(predictions, recorded['predictions']))
        raise ReplayMismatch(f'TAV argmax/label replay mismatch: {differences} changed predictions; do not hide CPU/GPU differences')
    for name in ('weighted_f1', 'accuracy', 'macro_f1'):
        if actual[name] != expected[name]:
            raise ReplayMismatch(f'TAV {name} differs: {actual[name]} != {expected[name]}')
    if [r['f1'] for r in actual['per_class']] != expected['class_f1']:
        raise ReplayMismatch('TAV per-class F1 replay differs')
    return dict(predictions_exact=True, labels_exact=True, metrics_exact=True,
                selected_epoch=expected['epoch'] if 'epoch' in expected else None)


def sample_stats(values):
    return dict(mean=statistics.mean(values), sd=statistics.stdev(values))


def summarize(payloads):
    rows=[]
    for payload in payloads:
        for keep, result in payload['results'].items():
            rows.append(dict(variant=payload['job']['variant'], seed=payload['job']['seed'],
                             input=keep, **result['metrics']))
    index={(r['variant'],r['seed'],r['input']):r for r in rows}
    if len(index) != len(rows):raise ValueError('duplicate inference condition')
    names=[r['name'] for r in rows[0]['per_class']];disgust=names.index('disgust')
    groups=[]
    for variant in RUN_ROOTS:
        for keep in INPUTS:
            members=[index[(variant,seed,keep)] for seed in SEEDS]
            group=dict(variant=variant,input=keep,n=3)
            for key in ('weighted_f1','accuracy','macro_f1'):group[key]=sample_stats([r[key] for r in members])
            group['per_class']=[dict(name=name,index=i,
                **{key:sample_stats([r['per_class'][i][key] for r in members])
                   for key in ('precision','recall','f1','support','predicted_count')})
                for i,name in enumerate(names)]
            groups.append(group)
    def paired(a,b):
        return dict(seed=a['seed'], weighted_f1_pp=100*(a['weighted_f1']-b['weighted_f1']),
                    accuracy_pp=100*(a['accuracy']-b['accuracy']),
                    macro_f1_pp=100*(a['macro_f1']-b['macro_f1']),
                    disgust_precision_pp=100*(a['per_class'][disgust]['precision']-b['per_class'][disgust]['precision']),
                    disgust_recall_pp=100*(a['per_class'][disgust]['recall']-b['per_class'][disgust]['recall']),
                    disgust_f1_pp=100*(a['per_class'][disgust]['f1']-b['per_class'][disgust]['f1']),
                    per_class=[dict(name=name, **{key+'_pp':100*(a['per_class'][i][key]-b['per_class'][i][key])
                                   for key in ('precision','recall','f1')}) for i,name in enumerate(names)])
    def comparison(entries, **description):
        result=dict(description,per_seed=entries)
        for key in ('weighted_f1_pp','accuracy_pp','macro_f1_pp','disgust_precision_pp','disgust_recall_pp','disgust_f1_pp'):
            result[key]=sample_stats([e[key] for e in entries])
        result.update(positive_seeds=sum(e['weighted_f1_pp']>0 for e in entries),
                      zero_seeds=sum(e['weighted_f1_pp']==0 for e in entries),
                      negative_seeds=sum(e['weighted_f1_pp']<0 for e in entries))
        return result
    cross=[comparison([paired(index[('T3a',seed,keep)], index[('F1_linear',seed,keep)]) for seed in SEEDS],
                      comparison='T3a-F1_linear',input=keep) for keep in INPUTS]
    removal=[comparison([paired(index[(variant,seed,keep)],index[(variant,seed,'tav')]) for seed in SEEDS],
                        comparison=f'{keep}-tav',variant=variant,input=keep)
             for variant in RUN_ROOTS for keep in INPUTS if keep!='tav']
    return dict(runs=rows,groups=groups,variant_comparisons=cross,input_removal_comparisons=removal,
                disgust_f1_at_least_34=[dict(variant=r['variant'],seed=r['seed'],input=r['input'],
                    precision=r['per_class'][disgust]['precision'],recall=r['per_class'][disgust]['recall'],
                    f1=r['per_class'][disgust]['f1'],predicted_count=r['per_class'][disgust]['predicted_count'])
                    for r in rows if r['per_class'][disgust]['f1']>=.34],
                standard_deviation='sample SD ddof=1',seeds=list(SEEDS),
                interpretation='Fixed checkpoint inference removal; not independently trained single-modality models; no causal gradient-pollution claim.')


def audit_t3b(path):
    path=Path(path)
    if not path.is_file():return dict(source=str(path),found=False,reason='not found in the bounded provided result file')
    payload=json.loads(path.read_text());rows=[]
    for row in payload.get('runs',[]):
        if row.get('dataset')=='meld' and row.get('variant')=='T3b' and row.get('state')=='completed':
            i=row['classes'].index('disgust')
            rows.append(dict(seed=row['seed'],disgust_f1_pct=100*row['class_f1'][i]))
    if len(rows)!=3:return dict(source=str(path),found=False,reason='complete T3b triplet absent',rows=rows)
    mean=statistics.mean(r['disgust_f1_pct'] for r in rows)
    return dict(source=str(path),source_sha256=sha256(path),found=True,rows=rows,
                mean_disgust_f1_pct=mean,mean_matches_25_36_to_2dp=round(mean,2)==25.36,
                any_seed_matches_25_36_to_2dp=any(round(r['disgust_f1_pct'],2)==25.36 for r in rows))


def run_job(job, code, output, device):
    started=utc();timer=time.monotonic();code=Path(code).resolve();output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    marker=code.parent/'source_commit.txt';assert marker.read_text().strip()==EVALUATION_COMMIT
    if device=='cpu':assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.path.insert(0,str(code))
    import numpy as np
    import sklearn
    import torch
    from torch.utils.data import DataLoader
    from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
    from dialogue_mixer.model import DialogueMMMixer,MixerConfig
    from dialogue_mixer.train import move_batch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run=Path(job['run']);cfg=json.loads((run/'config.json').read_text())
    selected=json.loads((run/'best_test_metrics.json').read_text())
    recorded=json.loads((run/'best_test_predictions.json').read_text())
    assert cfg['model']['dataset']=='meld' and cfg['training']['seed']==job['seed']
    assert cfg['selection']=='strict_peak_test_wf1'
    checkpoint=run/'best_test.pt';saved=torch.load(checkpoint,map_location='cpu')
    assert saved['epoch']==selected['epoch']
    assert sha256(cfg['training']['pickle'])==cfg['pickle_sha256']
    model=DialogueMMMixer(MixerConfig(**cfg['model']));model.load_state_dict(saved['model'],strict=True)
    model.to(device).eval()
    preprocessing={}
    norm=cfg.get('normalization')
    if norm is not None:
        from dialogue_mixer.normalization import FeatureZScore
        normalizer=FeatureZScore.load(norm['path'],dataset='meld',feature_sha256=cfg['pickle_sha256'])
        assert normalizer.sha256==norm['sha256']
        preprocessing=dict(normalizer=normalizer,normalization_modalities=norm['modalities'])
    data=CSSDialogueDataset(cfg['training']['pickle'],'meld','test',dialogue_ids=cfg['training']['test_ids'],**preprocessing)
    assert data.dialogue_ids==cfg['test_dialogue_ids'] and len(data.dialogue_ids)==280
    loader=DataLoader(data,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=collate_dialogues)
    names=list(cfg['classes']);results={};proof=None
    with torch.no_grad():
        for keep in INPUTS:
            labels=[];predictions=[]
            for batch in loader:
                batch=remove_modalities(move_batch(batch,torch.device(device)),keep)
                value=model(batch);valid=batch['umask'].bool()
                for i,m in enumerate('tav'):
                    if m not in keep:
                        assert not value['physical_available'][...,i].any()
                        assert not torch.count_nonzero(value['hidden'][...,i,:])
                        assert not torch.count_nonzero(value['routes'][...,i,:])
                        assert not torch.count_nonzero(value['routes'][...,:,i])
                        if cfg['model']['fusion_mode'] in ('concat','weighted_concat'):
                            assert not torch.count_nonzero(value['fused'].reshape(*valid.shape,3,cfg['model']['dim'])[...,i,:])
                labels.extend(batch['labels'][valid].cpu().tolist())
                predictions.extend(value['logits'].argmax(-1)[valid].cpu().tolist())
            metrics=classification_metrics(labels,predictions,names)
            assert metrics['test_samples']==2610
            if keep=='tav':proof=verify_tav_replay(metrics,labels,predictions,selected,recorded)
            results[keep]=dict(metrics=metrics,labels=labels,predictions=predictions)
    value=dict(state='completed',job=job,classes=names,results=results,tav_replay=proof,
               checkpoint=dict(path=str(checkpoint),sha256=sha256(checkpoint),selected_epoch=selected['epoch']),
               evaluation=dict(code=str(code),source_commit=EVALUATION_COMMIT,
                   source_sha256={p.name:sha256(p) for p in sorted((code/'dialogue_mixer').glob('*.py'))},
                   script_sha256=sha256(__file__),device=device,pid=os.getpid(),parent_pid=os.getppid(),
                   started_at=started,finished_at=utc(),elapsed_seconds=time.monotonic()-timer,
                   command=sys.argv,environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                   torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                   torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads()),
               training=dict(source_commit=cfg['source_commit'],source_sha256=cfg['source_sha256'],
                   model=cfg['model'],config_sha256=sha256(run/'config.json')),
               data=dict(path=cfg['training']['pickle'],sha256=cfg['pickle_sha256'],
                   test_dialogue_ids=cfg['test_dialogue_ids'],normalization=norm))
    write_json(output/'result.json',value);write_json(output/'status.json',dict(state='completed',tav_replay_exact=True,conditions=4))
    print(json.dumps(dict(job=job['id'],state='completed',conditions=4,tav_replay_exact=True)),flush=True)


def controller(root,code,workers,device):
    root=Path(root);state_path=root/'state.json';assert workers in (1,2)
    if state_path.exists():raise FileExistsError(state_path)
    (root/'runs').mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    jobs=[dict(j,state='queued') for j in make_jobs()]
    state=dict(state='running',started_at=utc(),controller_pid=os.getpid(),command=sys.argv,
               code=code,script_sha256=sha256(__file__),device=device,workers=workers,jobs=jobs)
    write_json(state_path,state);children={}
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='' if device=='cpu' else os.environ['CUDA_VISIBLE_DEVICES'],
                     OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    while True:
        for name,child in list(children.items()):
            code_status=child.poll()
            if code_status is None:continue
            job=next(j for j in jobs if j['id']==name)
            job.update(state='completed' if code_status==0 else 'failed',returncode=code_status,finished_at=utc())
            if code_status==0:
                result=json.loads((root/'runs'/name/'result.json').read_text())
                assert result['tav_replay']['predictions_exact'] and result['tav_replay']['metrics_exact'] and len(result['results'])==4
            children.pop(name)
        failed=any(j['state']=='failed' for j in jobs)
        if failed:
            for j in jobs:
                if j['state']=='queued':j.update(state='blocked',reason='another fixed TAV replay failed; inspect before retry')
        while not failed and len(children)<workers:
            queued=next((j for j in jobs if j['state']=='queued'),None)
            if queued is None:break
            output=root/'runs'/queued['id'];command=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--job-id',queued['id'],'--code',code,'--output',str(output),'--device',device]
            with (root/'logs'/f"{queued['id']}.log").open('x') as log:
                child=subprocess.Popen(command,cwd=code,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            queued.update(state='running',pid=child.pid,command=command,environment={k:environment[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},started_at=utc())
            children[queued['id']]=child
        if not children and all(j['state'] in ('completed','failed','blocked') for j in jobs):
            state.update(state='completed' if not failed else 'failed',finished_at=utc());write_json(state_path,state);return 0 if not failed else 1
        write_json(state_path,state);time.sleep(1)


def collect(root,output):
    script="""import json
from pathlib import Path
r=Path(ROOT);state=json.loads((r/'state.json').read_text());assert state['state']=='completed'
payloads=[json.loads((r/'runs'/j['id']/'result.json').read_text()) for j in state['jobs']]
print(json.dumps({'state':state,'payloads':payloads}))
""".replace('ROOT',repr(root))
    raw=subprocess.check_output(['ssh','biggpu',PYTHON,'-'],input=script,text=True)
    payload=json.loads(raw);assert len(payload['payloads'])==6
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for row in payload['payloads']:write_json(output/'runs'/row['job']['id']/'result.json',row)
    write_json(output/'controller_state.json',payload['state'])
    summary=summarize(payload['payloads']);write_json(output/'summary.json',summary)
    repo=Path(__file__).resolve().parents[2]
    audit=audit_t3b(repo/'results/dialogue_css_power_ffn_20261210/summary.json');write_json(output/'t3b_25_36_audit.json',audit)
    names=[r['name'] for r in summary['runs'][0]['per_class']];i=names.index('disgust')
    lines=['# MELD 固定checkpoint输入移除诊断','',
           'F1-linear与T3a，各seeds0/1/42；每个固定原始best_test checkpoint只做tav/ta/tv/t推理，共24组。没有重训或按删除输入重新选择epoch。TAV预测、标签、WF1/ACC/MacroF1与逐类F1必须精确重放。','',
           '输入删除覆盖整段对话；相应raw vector置零，有显式physical mask时同步置false，M行列和concat块已检查为零。仅T推理不等同单文本独立训练，也不据此证明梯度污染或任何唤醒根因。','',
           '| 模型 | seed | 输入 | WF1 (%) | ACC (%) | Macro F1 (%) | Disgust P (%) | Disgust R (%) | Disgust F1 (%) | Disgust预测数 |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['runs']:
        d=r['per_class'][i];lines.append(f"| {r['variant']} | {r['seed']} | {r['input']} | {r['weighted_f1']*100:.4f} | {r['accuracy']*100:.4f} | {r['macro_f1']*100:.4f} | {d['precision']*100:.4f} | {d['recall']*100:.4f} | {d['f1']*100:.4f} | {d['predicted_count']} |")
    lines+=['','## 三种子均值与样本SD','', '| 模型 | 输入 | WF1 mean±SD (%) | Disgust P mean±SD (%) | Disgust R mean±SD (%) | Disgust F1 mean±SD (%) |','|---|---|---:|---:|---:|---:|']
    for g in summary['groups']:
        fmt=lambda x:f"{x['mean']*100:.4f}±{x['sd']*100:.4f}"
        d=g['per_class'][i];lines.append(f"| {g['variant']} | {g['input']} | {fmt(g['weighted_f1'])} | {fmt(d['precision'])} | {fmt(d['recall'])} | {fmt(d['f1'])} |")
    lines+=['','配对差值、全部7类precision/recall/F1/support、预测计数、混淆矩阵与逐句预测保存在summary.json与runs/*/result.json。统计SD为样本标准差ddof1。','',
            '## T3b 25.36核对','',json.dumps(audit,ensure_ascii=False,indent=2)]
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(state='completed',conditions=len(summary['runs']),tav_replays=6,
                         disgust34=summary['disgust_f1_at_least_34'],t3b_audit=audit),ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('controller','worker','collect'))
    p.add_argument('--code',default=FROZEN_CODE);p.add_argument('--root',default=REMOTE_ROOT)
    p.add_argument('--output');p.add_argument('--job-id');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--device',default='cpu');args=p.parse_args()
    if args.action=='controller':return controller(args.root,args.code,args.workers,args.device)
    if args.action=='collect':return collect(args.root,args.output or 'results/dialogue_css_exit_adapter_inputs_20261210')
    job=next(j for j in make_jobs() if j['id']==args.job_id)
    try:return run_job(job,args.code,args.output,args.device)
    except Exception as error:
        if args.output:write_json(Path(args.output)/'failure.json',dict(state='failed',type=type(error).__name__,error=str(error),time=utc(),pid=os.getpid(),command=sys.argv))
        raise


if __name__=='__main__':raise SystemExit(main())
