"""Observe frozen F1-linear temporal attention without changing forward outputs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

COMMIT='ed4ccf7eed7bd518123c767904628ce452b6c854'
CODE='/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_PowerFFN_20261210/code'
RUN_ROOT='/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExtendedAxes_20261210'
REMOTE_ROOT='/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_AttentionDistance_20261210'
PYTHON='/data2/yb/reproduction_envs/s0/bin/python'
BUCKETS=('t0','t1','t2','t3','t4plus')
COHORTS=('all_valid','long_prefix')
COUNTERS=('valid_queries','active_queries','missing_queries','rows_with_keys','mass_rows',
          'empty_relation_queries','no_history_queries','history_eligible_queries',
          'lag_weighted_sum','uniform_lag_weighted_sum','decay_sum','decay_count','gate_sum','gate_count')
SUM_FIELDS=COUNTERS+tuple(prefix+b for prefix in ('sum_','uniform_sum_','eligible_queries_','eligible_keys_') for b in BUCKETS)
EXPECTED_SOURCE={'__init__.py': '58a1519b72d4d8dbf06d73873695e4755561673a5f3b5f1362cd9f34709c0117', '__main__.py': '073701da964262260a3b7792670ea18892804f653904d4c5d4384183fc72fd98', 'data.py': 'beafb88ff6453f33987773aed436463d7ce3f028a54e5231ac7e49bcb21aec5d', 'loss.py': '49c802cfa6c17fecdd87a1c11d3fb5b6f563245ef491086f0bfaa9e7bf5b214f', 'model.py': 'f4ea48dca31c681904359b2e30eddf9f0448ca368040326dd018a492860f69ba', 'normalization.py': '73de73790c69f6f8abbb53b1f23c7230b91e940465dcf4b11b10e861ae960b21', 'temporal_specialization.py': '0ffaba032691093200b2513b54a14ec6c880b2fff227a906c911172ae89f17ed', 'train.py': 'a37d909389fac92c528cc8d04184908a68007f086ab301a797f09183d9ff4d46'}


class ReplayMismatch(RuntimeError):pass


def utc():return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def make_jobs():
    return [dict(id=f'{dataset}_F1_linear_seed{seed}',dataset=dataset,seed=seed,
                 run=f'{RUN_ROOT}/runs/{dataset}_F1_linear_seed{seed}')
            for dataset in ('iemocap','meld') for seed in (0,1,42)]


def effective_gate(raw,has_intra,has_inter):
    import torch
    gate=raw.sigmoid()
    gate=torch.where(~has_inter,torch.ones_like(gate),gate)
    return torch.where(~has_intra,torch.zeros_like(gate),gate)


def finish(row):
    row=dict(row);den=row['mass_rows'];history=sum(row['sum_'+b] for b in BUCKETS[1:])
    reference_history=sum(row['uniform_sum_'+b] for b in BUCKETS[1:])
    for b in BUCKETS:
        row['mass_'+b]=row['sum_'+b]/den if den else None
        row['uniform_mass_'+b]=row['uniform_sum_'+b]/den if den else None
        if b!='t0':
            row['history_fraction_'+b]=row['sum_'+b]/history if history else None
            row['uniform_history_fraction_'+b]=row['uniform_sum_'+b]/reference_history if reference_history else None
    row['history_attention_sum']=history;row['uniform_history_attention_sum']=reference_history
    row['history_weighted_mean_lag']=row['lag_weighted_sum']/history if history else None
    row['uniform_history_weighted_mean_lag']=row['uniform_lag_weighted_sum']/reference_history if reference_history else None
    row['learned_softplus_decay']=row['decay_sum']/row['decay_count'] if row['decay_count'] else None
    row['mean_effective_intra_gate']=row['gate_sum']/row['gate_count'] if row['gate_count'] else None
    return row


class DistanceAccumulator:
    def __init__(self):self.sums={};self.calls=0

    def add(self,block,modality,relation,weights,allowed,active,valid,decays=None,uniform=None,gate=None):
        import torch
        n,heads,length,key_length=weights.shape
        assert length==key_length and active.shape==(n,length) and valid.shape==active.shape
        assert allowed.shape==(n,length,length) and allowed.dtype==torch.bool
        assert weights.is_floating_point() and torch.isfinite(weights).all() and (weights>=0).all()
        assert not (active&~valid).any()
        positions=torch.arange(length,device=weights.device);lag=positions[:,None]-positions[None,:]
        assert not allowed.masked_select((lag<0)[None].expand_as(allowed)).any()
        forbidden=(~allowed)[:,None].expand_as(weights)
        assert not torch.count_nonzero(weights.masked_select(forbidden)), 'future/missing/padded/relation-forbidden mass must be zero'
        has=allowed.any(-1)
        assert torch.allclose(weights.sum(-1),has[:,None].expand(n,heads,length).to(weights.dtype),rtol=0,atol=2e-6)
        if uniform is None:
            uniform=allowed.to(weights.dtype)/allowed.sum(-1,keepdim=True).clamp_min(1)
            uniform=uniform[:,None].expand_as(weights)
        assert uniform.shape==weights.shape and torch.isfinite(uniform).all()
        assert not torch.count_nonzero(uniform.masked_select(forbidden))
        assert torch.allclose(uniform.sum(-1),has[:,None].expand(n,heads,length).to(uniform.dtype),rtol=0,atol=2e-6)
        masks=(lag==0,lag==1,lag==2,lag==3,lag>=4)
        # Only the small bucket-reduced tensors become float64; never copy full attention to float64.
        mass=[(weights*mask).sum(-1).double() for mask in masks]
        ref=[(uniform*mask).sum(-1).double() for mask in masks]
        eligible=[(allowed&mask).any(-1) for mask in masks]
        key_counts=[(allowed&mask).sum(-1) for mask in masks]
        history_allowed=(allowed&(lag>0)).any(-1)
        lag_mass=(weights*lag.clamp_min(0)).sum(-1).double()
        ref_lag_mass=(uniform*lag.clamp_min(0)).sum(-1).double()
        for cohort in COHORTS:
            valid_query=valid if cohort=='all_valid' else valid&(positions[None]>=4)
            active_query=active&valid_query;rows=active_query if relation=='gate_mixed' else active_query&has
            for h in range(heads):
                key=(block,modality,h,relation,cohort)
                if key not in self.sums:
                    self.sums[key]=dict(block=block,modality=modality,head=h,relation=relation,cohort=cohort,
                                        **{name:0 for name in SUM_FIELDS})
                row=self.sums[key]
                additions=dict(valid_queries=int(valid_query.sum()),active_queries=int(active_query.sum()),
                    missing_queries=int((valid_query&~active).sum()),rows_with_keys=int((active_query&has).sum()),mass_rows=int(rows.sum()),
                    empty_relation_queries=int((active_query&~has).sum()),no_history_queries=int((active_query&~history_allowed).sum()),
                    history_eligible_queries=int((active_query&history_allowed).sum()),
                    lag_weighted_sum=float(lag_mass[:,h][rows].sum()),uniform_lag_weighted_sum=float(ref_lag_mass[:,h][rows].sum()))
                if decays is not None:
                    additions.update(decay_sum=float(decays[h]),decay_count=1)
                if gate is not None:additions.update(gate_sum=float(gate[active_query].double().sum()),gate_count=int(active_query.sum()))
                for i,b in enumerate(BUCKETS):
                    additions['sum_'+b]=float(mass[i][:,h][rows].sum());additions['uniform_sum_'+b]=float(ref[i][:,h][rows].sum())
                    additions['eligible_queries_'+b]=int((eligible[i]&active_query).sum())
                    additions['eligible_keys_'+b]=int(key_counts[i][active_query].sum())
                for name,amount in additions.items():row[name]+=amount
        self.calls+=1

    def records(self):return [finish(self.sums[k]) for k in sorted(self.sums)]


class TemporalObserver:
    """Every callback returns None: observe actual tensors without replacing inputs/outputs."""
    def __init__(self,temporal,block,accumulator):
        if temporal.training or not temporal.causal or not temporal.temporal_upgrade or not temporal.speaker_decoupling:
            raise ValueError('requires eval upgraded causal speaker-decoupled L')
        self.layer=temporal;self.block=block;self.accumulator=accumulator;self.calls=0;self.attention_calls=0
        self.valid=None;self.current=None
        self.handles=[temporal.register_forward_pre_hook(self.start),
                      temporal.attention_dropout.register_forward_pre_hook(self.attention),
                      temporal.gate.register_forward_hook(self.raw_gate),temporal.register_forward_hook(self.end)]

    def set_valid(self,valid):self.valid=valid.detach()

    def start(self,module,args):
        assert self.current is None and self.valid is not None
        value,available,speakers=args
        assert not module.training and value.device.type=='cpu' and torch_finite(value)
        assert not (available&~self.valid.unsqueeze(-1)).any()
        assert not value.masked_select(~available.unsqueeze(-1).expand_as(value)).count_nonzero()
        self.current=dict(available=available.detach(),speakers=speakers.detach(),weights=[],raw_gate=None)

    def attention(self,module,args):
        assert self.current is not None and not module.training
        self.current['weights'].append(args[0].detach());self.attention_calls+=1

    def raw_gate(self,module,args,output):
        assert self.current is not None and self.current['raw_gate'] is None and torch_finite(output)
        self.current['raw_gate']=output.detach()

    def end(self,module,args,output):
        import torch
        c=self.current;assert c is not None and len(c['weights'])==2 and c['raw_gate'] is not None
        available,speakers=c['available'],c['speakers'];batch,length,modalities=available.shape
        active=available.permute(0,2,1).reshape(batch*modalities,length)
        position=torch.arange(length);causal=position[None,:]<=position[:,None]
        pairs=active[:,:,None]&active[:,None,:]&causal
        same=(speakers@speakers.transpose(1,2))>.5
        same=same[:,None].expand(batch,modalities,length,length).reshape(batch*modalities,length,length)
        allowed=(pairs&same,pairs&~same)
        gate=effective_gate(c['raw_gate'],allowed[0].any(-1,keepdim=True),allowed[1].any(-1,keepdim=True))
        assert torch_finite(gate) and ((gate>=0)&(gate<=1)).all()
        refs=[(mask.float()/mask.sum(-1,keepdim=True).clamp_min(1))[:,None].expand_as(c['weights'][0]) for mask in allowed]
        g=gate[:,None];mixed=g*c['weights'][0]+(1-g)*c['weights'][1]
        uniform=g*refs[0]+(1-g)*refs[1]
        heads=module.heads;decays=torch.nn.functional.softplus(module.raw_decay.detach())
        for mi,modality in enumerate('tav'):
            indices=torch.arange(batch)*modalities+mi
            for ri,relation in enumerate(('intra','inter')):
                self.accumulator.add(self.block,modality,relation,c['weights'][ri][indices],allowed[ri][indices],
                                     active[indices],self.valid,decays[mi,ri])
            self.accumulator.add(self.block,modality,'gate_mixed',mixed[indices],pairs[indices],active[indices],
                                 self.valid,uniform=uniform[indices],gate=gate[indices,:,0])
        assert torch_finite(output)
        self.current=None;self.calls+=1

    def close(self):
        for handle in self.handles:handle.remove()
        assert self.current is None and self.attention_calls==2*self.calls


def torch_finite(tensor):
    import torch
    return bool(torch.isfinite(tensor).all())


def pool_rows(rows,mode):
    groups={}
    if mode not in ('full_heads','all_blocks_modalities_heads'):raise ValueError(mode)
    for row in rows:
        keys=('cohort','relation','block','modality') if mode=='full_heads' else ('cohort','relation')
        identity={k:row[k] for k in keys}
        for k in ('dataset','seed'):
            if k in row:identity[k]=row[k]
        key=tuple(identity.items())
        if key not in groups:groups[key]=dict(identity,head='all',pooled_head_count=0,**{name:0 for name in SUM_FIELDS})
        groups[key]['pooled_head_count']+=1
        for name in SUM_FIELDS:groups[key][name]+=row[name]
    return [finish(v) for v in groups.values()]


def metrics(labels,predictions,classes):
    from sklearn.metrics import accuracy_score,f1_score
    return dict(weighted_f1=float(f1_score(labels,predictions,average='weighted',zero_division=0)),
                macro_f1=float(f1_score(labels,predictions,average='macro',zero_division=0)),accuracy=float(accuracy_score(labels,predictions)),
                class_f1=f1_score(labels,predictions,labels=list(range(classes)),average=None,zero_division=0).tolist())


def verify_replay(labels,predictions,expected,recorded):
    if labels!=recorded['labels'] or predictions!=recorded['predictions']:raise ReplayMismatch('fixed TAV predictions/labels differ: stop and inspect CPU replay')
    actual=metrics(labels,predictions,len(expected['class_f1']))
    for k in ('weighted_f1','macro_f1','accuracy','class_f1'):
        if actual[k]!=expected[k]:raise ReplayMismatch('fixed TAV metric differs: '+k)
    return dict(predictions_exact=True,labels_exact=True,metrics_exact=True,metrics=actual)


def protocol():
    return dict(split='original test, selected checkpoint held fixed',buckets=dict(t0='current utterance',t1='lag1',t2='lag2',t3='lag3',t4plus='lag>=4'),
        distance='original absolute dialogue positions; missing gaps and speaker transitions are never renumbered',
        cohorts=dict(all_valid='all valid original utterances; means only physically active queries',long_prefix='original zero-based query position >=4'),
        relation_mean_denominator='physically active query rows with allowed keys; empty relation rows excluded and separately counted',
        mixed_mean_denominator='all physically active queries; gate fallback exactly follows original has_keys logic',
        history_fraction='ratio of sums: sum(bucket history attention)/sum(all lag>=1 attention); self excluded, undefined when denominator zero',
        history_mean_lag='ratio of history attention weighted original lag sum to history attention mass; not mean of per-row lag means',
        uniform='uniform over allowed keys within each relation; mixed uniform uses same effective gate as observed attention',
        pooled_counts='full_heads and all_blocks_modalities_heads counts are head-query observations, not unique utterance counts',
        eligible_queries='physical active query has >=1 mask-allowed key in bucket, independent of learned probability; eligible_keys counts all allowed keys',
        no_history='physical active query has no mask-allowed lag>=1 keys; may overlap empty relation rows',
        gate_mixed='g*intra+(1-g)*inter coefficient distribution only; relation output projections/value/output magnitudes are not feature contribution',
        interpretation='Attention distributions are observational and cannot establish causal contribution or Conv redundancy',
        standard_deviation='sample SD across seeds0,1,42, ddof=1')


def run_job(job,code,output):
    started=utc();timer=time.monotonic();code=Path(code).resolve();output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert (code.parent/'source_commit.txt').read_text().strip()==COMMIT
    source={p.name:sha256(p) for p in sorted((code/'dialogue_mixer').glob('*.py'))};assert source==EXPECTED_SOURCE
    sys.path.insert(0,str(code))
    import torch
    import numpy as np
    from torch.utils.data import DataLoader
    from dialogue_mixer.model import MixerConfig,DialogueMMMixer
    from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run=Path(job['run']);cfg=json.loads((run/'config.json').read_text());checkpoint=run/'best_test.pt'
    selected=json.loads((run/'best_test_metrics.json').read_text());recorded=json.loads((run/'best_test_predictions.json').read_text())
    assert cfg['model']['dataset']==job['dataset'] and cfg['training']['seed']==job['seed']
    assert cfg['normalization'] is None and cfg['class_weight_policy']=='none' and not cfg['training']['class_weight']
    assert cfg['model']['temporal_upgrade'] and cfg['model']['temporal_sharing']=='shared' and cfg['model']['causal']
    assert cfg['model']['fusion_mode']=='concat' and cfg['model']['classifier_head']=='linear'
    assert cfg['selection']=='strict_peak_test_wf1' and sha256(cfg['training']['pickle'])==cfg['pickle_sha256']
    model=DialogueMMMixer(MixerConfig(**cfg['model']));saved=torch.load(checkpoint,map_location='cpu')
    assert saved['epoch']==selected['epoch'];model.load_state_dict(saved['model'],strict=True);model.cpu().eval()
    assert not model.uses_auxiliary_heads
    data=CSSDialogueDataset(cfg['training']['pickle'],job['dataset'],'test',dialogue_ids=cfg['training']['test_ids'])
    assert data.dialogue_ids==cfg['test_dialogue_ids'];a=DistanceAccumulator()
    observers=[TemporalObserver(block.temporal,i,a) for i,block in enumerate(model.blocks)]
    labels=[];predictions=[];batches=0
    try:
        with torch.no_grad():
            for batch in DataLoader(data,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=collate_dialogues):
                for observer in observers:observer.set_valid(batch['umask'].bool())
                result=model(batch);valid=batch['umask'].bool();labels.extend(batch['labels'][valid].tolist());predictions.extend(result['logits'].argmax(-1)[valid].tolist());batches+=1
    finally:
        for observer in observers:observer.close()
    assert all(o.calls==batches for o in observers)
    proof=verify_replay(labels,predictions,selected,recorded)
    rows=[dict(dataset=job['dataset'],seed=job['seed'],**r) for r in a.records()]
    result=dict(state='completed',job=job,rows=rows,full_heads=pool_rows(rows,'full_heads'),
        all_blocks_modalities_heads=pool_rows(rows,'all_blocks_modalities_heads'),protocol=protocol(),tav_replay=proof,
        checkpoint=dict(path=str(checkpoint),sha256=sha256(checkpoint),selected_epoch=selected['epoch']),
        data=dict(path=cfg['training']['pickle'],sha256=cfg['pickle_sha256'],test_dialogue_ids=data.dialogue_ids,samples=len(labels)),
        config=cfg,config_sha256=sha256(run/'config.json'),
        execution=dict(source_commit=COMMIT,source_sha256=source,code=str(code),script_sha256=sha256(__file__),
            pid=os.getpid(),parent_pid=os.getppid(),command=sys.argv,started_at=started,finished_at=utc(),elapsed_seconds=time.monotonic()-timer,
            device='cpu',torch=torch.__version__,numpy=np.__version__,torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
            environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}),
        assertions=dict(temporal_calls_per_batch=[o.calls/batches for o in observers],attention_calls_per_temporal=2,
            actual_attention_observed=True,hooks_return_no_replacement=True,future_padding_missing_relation_forbidden_mass_zero=True,
            finite_nonnegative_attention_and_unit_nonempty_rows=True,uniform_masks_checked=True,original_checkpoint_predictions_exact=True))
    write_json(output/'result.json',result)
    print(json.dumps(dict(id=job['id'],state='completed',replay_exact=True,head_rows=len(rows),seconds=time.monotonic()-timer)),flush=True)


def controller(root,code,workers):
    root=Path(root);state_path=root/'state.json'
    if state_path.exists():raise FileExistsError(state_path)
    if workers not in (1,2):raise ValueError('CPUworkers1or2 only')
    (root/'runs').mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    jobs=[dict(j,state='queued') for j in make_jobs()];children={}
    state=dict(state='running',jobs=jobs,workers=workers,controller_pid=os.getpid(),started_at=utc(),command=sys.argv,script_sha256=sha256(__file__))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    while True:
        for name,child in list(children.items()):
            rc=child.poll()
            if rc is None:continue
            j=next(j for j in jobs if j['id']==name);j.update(state='completed' if rc==0 else 'failed',returncode=rc,finished_at=utc());children.pop(name)
        failed=any(j['state']=='failed' for j in jobs)
        if failed:
            for j in jobs:
                if j['state']=='queued':j.update(state='blocked',reason='replay or attention invariant failed; inspect before retry')
        while not failed and len(children)<workers:
            j=next((j for j in jobs if j['state']=='queued'),None)
            if j is None:break
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'worker','--job-id',j['id'],'--code',code,'--output',str(root/'runs'/j['id'])]
            with (root/'logs'/(j['id']+'.log')).open('x') as stream:child=subprocess.Popen(cmd,cwd=code,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            j.update(state='running',pid=child.pid,started_at=utc(),command=cmd,environment={k:env[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')});children[j['id']]=child
        if not children and all(j['state'] in ('completed','failed','blocked') for j in jobs):
            state.update(state='failed' if failed else 'completed',finished_at=utc());write_json(state_path,state);return int(failed)
        write_json(state_path,state);time.sleep(1)


def summarize(payloads):
    assert len(payloads)==6 and {p['job']['id'] for p in payloads}=={j['id'] for j in make_jobs()}
    for p in payloads:assert p['state']=='completed' and p['tav_replay']['predictions_exact'] and p['tav_replay']['metrics_exact']
    groups={}
    for p in payloads:
        for level in ('rows','full_heads','all_blocks_modalities_heads'):
            for row in p[level]:
                identity=dict(dataset=p['job']['dataset'],level=level,**{k:row[k] for k in ('cohort','relation','head')})
                for k in ('block','modality'):
                    if k in row:identity[k]=row[k]
                key=tuple(identity.items());groups.setdefault(key,[]).append(row)
    averaged=[]
    for key,rows in groups.items():
        assert sorted(r['seed'] for r in rows)==[0,1,42]
        summary=dict(key);summary.update(seeds=[0,1,42],n=3,per_seed=rows)
        numeric=[k for k,v in rows[0].items() if k not in ('seed','block','head','pooled_head_count') and (isinstance(v,(int,float)) or v is None)]
        summary['statistics']={}
        for field in numeric:
            values=[r[field] for r in rows if r[field] is not None]
            summary['statistics'][field]=dict(mean=statistics.mean(values) if values else None,
                sample_sd=statistics.stdev(values) if len(values)>1 else None,valid_seed_count=len(values))
        averaged.append(summary)
    return dict(state='completed',protocol=protocol(),groups=averaged,source_commit=COMMIT,
        runs=[dict(dataset=p['job']['dataset'],seed=p['job']['seed'],checkpoint=p['checkpoint'],tav_replay=p['tav_replay'],
                   source_commit=p['execution']['source_commit'],script_sha256=p['execution']['script_sha256']) for p in payloads])


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


def report(summary):
    lines=['# F1-linear历史注意力距离统计','',
        '固定原best_test checkpoint，使用原Test输入TAV；6/6逐预测、标签、WF1/ACC/MacroF1和逐类F1精确复现。只读CPU hooks不替换输出。',
        '距离使用原对话绝对位置，缺失模态不压缩，也不按说话人重新编号。gate-mixed仅是关系注意力系数混合，不是feature贡献。',
        '', '|数据集|cohort|当前mass|t−1 mass|t−2 mass|t−3 mass|t−4+ mass|history t−1+2 fraction|history t−4+ fraction|uniform history t−4+|历史加权lag|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in summary['groups']:
        if g['level']!='all_blocks_modalities_heads' or g['relation']!='gate_mixed':continue
        stats=g['statistics'];f=lambda k: f"{stats[k]['mean']*100:.2f}±{stats[k]['sample_sd']*100:.2f}"
        pairs=[r['history_fraction_t1']+r['history_fraction_t2'] for r in g['per_seed']]
        fmt=f'{100*statistics.mean(pairs):.2f}±{100*statistics.stdev(pairs):.2f}'
        lines.append('|'+ '|'.join([g['dataset'],g['cohort']]+[f('mass_'+b) for b in BUCKETS]+[fmt,f('history_fraction_t4plus'),f('uniform_history_fraction_t4plus'),f"{stats['history_weighted_mean_lag']['mean']:.3f}±{stats['history_weighted_mean_lag']['sample_sd']:.3f}"] )+'|')
    lines+=['','以上汇总将2blocks×3modalities×8heads按query-head观察数池化，每个seed先统计，再对3seeds计算mean±sampleSD(ddof1)。不是把逐行历史占比再平均。当前mass和其他mass均是含self原概率。history fraction单独排除self，使用sum(history bucket)/sum(all history)，无历史分母时为空。',
        '','均匀参考在每条关系内对mask允许的key均匀分配，gate-mixed使用同一个实际gate及原fallback。参考中的远程mass较大可能只是远程key数量多，不能直接当成模型偏好远程。',
        '','long_prefix只包含原querypos>=4，避免短对话缺乏t−4+候选。每bucket eligible queries、no-history、empty relation、missing counts均在每headCSV/summary中。原intra/inter均值只分母has_keys；gate-mixed只分母physical active queries。',
        '','所有head的softplus decay和history-weighted mean lag分别保存，不以跨head平均掩盖局部尺度差异。具体定义见summary.json.protocol。',
        '','这些是注意力系数的观察统计，不能据此证明Conv冗余或因果贡献。']
    return '\n'.join(lines)+'\n'


def collect(root,output):
    code="""import json
from pathlib import Path
root=Path(ROOT);state=json.loads((root/'state.json').read_text());assert state['state']=='completed'
print(json.dumps(dict(state=state,payloads=[json.loads((root/'runs'/j['id']/'result.json').read_text()) for j in state['jobs']])))
""".replace('ROOT',repr(root))
    data=json.loads(subprocess.check_output(['ssh','biggpu',PYTHON,'-'],input=code,text=True))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for payload in data['payloads']:write_json(output/'runs'/payload['job']['id']/'result.json',payload)
    summary=summarize(data['payloads']);write_json(output/'summary.json',summary);write_json(output/'controller_state.json',data['state'])
    for level in ('rows','full_heads','all_blocks_modalities_heads'):write_csv(output/(level+'.csv'),[r for p in data['payloads'] for r in p[level]])
    (output/'README.md').write_text(report(summary))
    print(json.dumps(dict(state='completed',checkpoints=6,replays_exact=6,summary_sha256=sha256(output/'summary.json'))))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('controller','worker','collect'))
    parser.add_argument('--root',default=REMOTE_ROOT);parser.add_argument('--code',default=CODE);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--job-id');parser.add_argument('--output');args=parser.parse_args()
    if args.action=='controller':return controller(args.root,args.code,args.workers)
    if args.action=='collect':return collect(args.root,args.output or 'results/dialogue_css_attention_distance_20261210')
    job=next(j for j in make_jobs() if j['id']==args.job_id)
    try:return run_job(job,args.code,args.output)
    except Exception as error:
        write_json(Path(args.output)/'failure.json',dict(state='failed',type=type(error).__name__,error=str(error),pid=os.getpid(),time=utc(),command=sys.argv));raise


if __name__=='__main__':raise SystemExit(main())
