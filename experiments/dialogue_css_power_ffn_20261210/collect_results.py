"""Collect fresh power/FFN runs against the pinned historical F1-linear controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
VARIANTS=('F1_linear','ZA','W015','W025','T3a','T3b')
COMPARISONS=(('ZA','F1_linear'),('W015','ZA'),('W025','ZA'),('T3a','F1_linear'),('T3b','T3a'))
FOCUS=('neutral','fear','disgust','sadness')


def load_queue():
    spec=importlib.util.spec_from_file_location('power_ffn_queue',HERE/'run_grid.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);return q


def load_reference(plan):
    path=Path(plan['raw_reference_summary'])
    if not path.is_absolute():path=REPO/path
    assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['raw_reference_sha256']
    original=json.loads(path.read_text())
    rows=[dict(r,reference_source=plan['raw_reference_summary'],reference_sha256=plan['raw_reference_sha256'])
          for r in original['runs'] if r['variant']==plan['raw_reference_variant']]
    assert len(rows)==6 and {(r['dataset'],r['seed']) for r in rows}=={(d,s) for d in ('iemocap','meld') for s in plan['seeds']}
    for r in rows:
        assert r['state']=='completed' and r['variant']=='F1_linear'
        assert r['fusion_mode']=='concat' and r['classifier_head']=='linear' and not r['normalization_modalities']
        assert r['temporal_sharing']=='shared' and r['static_groups']==1 and r.get('ffn_sharing','shared')=='shared'
        assert r['classes']==plan['datasets'][r['dataset']]['classes']
    return rows


def paired(index,dataset,left,right,seeds):
    entries=[]
    for seed in seeds:
        a,b=index.get((dataset,left,seed)),index.get((dataset,right,seed))
        if a and b and a['state']==b['state']=='completed':
            classes=a['classes'];assert classes==b['classes']
            entries.append(dict(seed=seed,weighted_f1_pp=100*(a['weighted_f1']-b['weighted_f1']),
                                accuracy_pp=100*(a['accuracy']-b['accuracy']),
                                class_f1_pp={c:100*(x-y) for c,x,y in zip(classes,a['class_f1'],b['class_f1'])}))
    complete=len(entries)==len(seeds)==3
    values=[e['weighted_f1_pp'] for e in entries]
    p=dict(dataset=dataset,comparison=f'{left}-{right}',n=len(entries),complete=complete,per_seed=entries,
           positive_seeds=sum(v>0 for v in values),tied_seeds=sum(v==0 for v in values),negative_seeds=sum(v<0 for v in values),
           all_positive=complete and all(v>0 for v in values))
    for metric in ('weighted_f1','accuracy'):
        v=[e[metric+'_pp'] for e in entries]
        p[metric]=dict(mean_pp=statistics.mean(v) if complete else None,sd_pp=statistics.stdev(v) if complete else None,
                       positive_seeds=sum(x>0 for x in v),tied_seeds=sum(x==0 for x in v),negative_seeds=sum(x<0 for x in v))
    return p


def summarize(rows,references,seeds):
    combined=list(references)+list(rows);index={(r['dataset'],r['variant'],r['seed']):r for r in combined}
    assert len(index)==len(combined)
    groups=[];pairs=[];class_statistics=[]
    for dataset in ('iemocap','meld'):
        for variant in VARIANTS:
            done=[index[(dataset,variant,s)] for s in seeds if (dataset,variant,s) in index and index[(dataset,variant,s)]['state']=='completed']
            complete=len(done)==len(seeds)==3;group=dict(dataset=dataset,variant=variant,n=len(done),complete=complete)
            for metric in ('weighted_f1','accuracy'):
                v=[r[metric] for r in done];group[metric]=dict(mean=statistics.mean(v) if complete else None,sd=statistics.stdev(v) if complete else None)
            groups.append(group)
            if done:
                for i,name in enumerate(done[0]['classes']):
                    v=[r['class_f1'][i] for r in done]
                    class_statistics.append(dict(dataset=dataset,variant=variant,class_name=name,n=len(done),complete=complete,
                        mean=statistics.mean(v) if complete else None,sd=statistics.stdev(v) if complete else None,
                        per_seed=[dict(seed=r['seed'],f1=r['class_f1'][i]) for r in done]))
        pairs.extend(paired(index,dataset,left,right,seeds) for left,right in COMPARISONS)
    return groups,pairs,class_statistics


def collect_payload(plan,state,artifacts):
    q=load_queue();assert state['state'] in ('completed','failed') and state['plan']==plan
    assert set(state['jobs'])=={j['id'] for j in q.make_jobs(plan)} and all(j['state'] in q.TERMINAL for j in state['jobs'].values())
    rows=[]
    for name,j in state['jobs'].items():
        row={k:j[k] for k in ('id','dataset','variant','seed','stage','state','fusion_mode','classifier_head','static_groups',
                             'temporal_sharing','ffn_sharing','normalization_modalities','class_weight','class_weight_power','dim','lr','epochs','batch_size')}
        if j['state']=='completed':
            files=artifacts[name];cfg=files['config.json'];proof=files['verification.json'];q.validate_result(plan,j,proof,cfg)
            assert cfg['source_commit']==state['source_commit'] and proof['selected']==files['best_test_metrics.json']
            history=files['history.json'];peak=max(history,key=lambda r:r['weighted_f1'])
            assert len(history)==j['epochs'] and peak['epoch']==proof['selected']['epoch'] and peak['weighted_f1']==proof['selected']['weighted_f1']
            row.update(files['best_test_metrics.json'],classes=cfg['classes'],parameter_count=cfg['parameter_count'],
                       class_weight_statistics=q.weight_statistics(cfg['train_class_counts'],cfg['class_weights'],cfg['class_weight_power']))
        else:row['failure']=j.get('failure','see remote log')
        rows.append(row)
    references=load_reference(plan);groups,pairs,class_statistics=summarize(rows,references,plan['seeds'])
    index={(r['dataset'],r['variant'],r['seed']):r for r in references+rows}
    secondary=[paired(index,d,'T3b','F1_linear',plan['seeds']) for d in ('iemocap','meld')]
    checks=[]
    for r in rows:
        if r['state']!='completed':continue
        base=index[(r['dataset'],'F1_linear',r['seed'])];expected=0
        if r['ffn_sharing']=='modality':expected+=plan['ffn_parameter_delta']
        if r['temporal_sharing']=='full':expected+=plan['full_temporal_parameter_delta']
        assert r['parameter_count']-base['parameter_count']==expected
        checks.append(dict(dataset=r['dataset'],variant=r['variant'],seed=r['seed'],added_parameters=expected))
    return dict(runs=rows,reference_runs=references,groups=groups,paired_comparisons=pairs,secondary_comparisons=secondary,
                class_f1_statistics=class_statistics,parameter_checks=checks,seeds=plan['seeds'],
                reference_summary=plan['raw_reference_summary'],reference_sha256=plan['raw_reference_sha256'],
                standard_deviation='sample standard deviation, ddof=1')


def render_report(s):
    lines=['# F1-linear：音频标准化、温和类别权重与分模态FFN','',
'30组新训练，seeds=[0,1,42]；另引用旧extended_axes的6组原始输入F1_linear作为历史参考，不冒充本批新训，也不使用F0作这些实验的基线。先ZA6，核验后W015/W025共12，再核验后T3a/T3b共12；只按完成/核验放行，负结果不阻止后续，失败/blocked完整保留。','',
'统一F1-linear：拼接768→C，Clean无辅助头/辅助CE/Entropy、L Upgrade、Static Signed M G1、因果上下文。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮；按精确test WF1提高选轮，同分保留首次。CSS Train/Test集合不变，MELD优化训练仍合并Train+Dev。','',
'ZA只新增音频Z-score；W015/W025在ZA上仅增加rho0.15/0.25的类别权重；T3a从原始输入F1_linear仅独立模态FFN及其Pre-LN，L仍共享；T3b在T3a上仅将L完整分模态独立。T3组不使用Z-score或类别权重。','',
'统计直接复用旧锁定JSON，不重新拟合。MELD统计仍仅官方Train9989句，优化仍合并11098句，Dev不拆；物理可用性在原始向量上确定，缺失向量不参与统计。旧统计源码commit与本批训练源码commit分开追踪，复制文件SHA必须一致。','',
'权重仅由实际训练标签计数计算：w_c=n_c^(-rho)/mean_c(n_c^(-rho))，算术类均值为1。主CE按每个batch有效话语的目标权重和归一化，即sum(w_y*NLL)/sum(w_y)，不是除以B；评测WF1/ACC口径不变。','',
'## 每个种子的分数','', '| 数据集 | 设置 | seed | 来源/状态 | 最佳轮 | WF1 (%) | ACC (%) | 参数量 |','|---|---|---:|---|---:|---:|---:|---:|']
    for r in s['reference_runs']+s['runs']:
        state='historical reference' if r['variant']=='F1_linear' else r['state']
        tail=f"{r['epoch']} | {r['weighted_f1']*100:.2f} | {r['accuracy']*100:.2f} | {r['parameter_count']:,}" if r['state']=='completed' else '— | — | — | —'
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {state} | {tail} |")
    lines+=['','## 完整三种子 mean±sample SD','', '| 数据集 | 设置 | 完成 | WF1 (%) | ACC (%) |','|---|---|---:|---:|---:|']
    for g in s['groups']:
        f=lambda k:f"{g[k]['mean']*100:.2f}±{g[k]['sd']*100:.2f}" if g['complete'] else '—'
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['n']}/3 | {f('weighted_f1')} | {f('accuracy')} |")
    lines+=['','只对完整核验的三种子组计算mean±SD，样本SD使用ddof=1。','',
'## 主要同种子配对','',
'ZA−F1_linear仅比较音频标准化；W015/W025−ZA仅比较rho；T3a−F1_linear仅比较分模态FFN；T3b−T3a仅比较额外独立L。权重组不直接对原始F1_linear归因，避免把音频标准化和权重混为一个改动。','',
'| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) |','|---|---|---:|---:|---:|']
    for p in s['paired_comparisons']:
        for e in p['per_seed']:lines.append(f"| {p['dataset']} | {p['comparison']} | {e['seed']} | {e['weighted_f1_pp']:+.4f} | {e['accuracy_pp']:+.4f} |")
    lines+=['','| 数据集 | 比较 | WF1正/平/负 | 平均ΔWF1±SD (pp) | 三种子全正 |','|---|---|---|---:|---|']
    for p in s['paired_comparisons']:
        value=f"{p['weighted_f1']['mean_pp']:+.4f}±{p['weighted_f1']['sd_pp']:.4f}" if p['complete'] else '—'
        lines.append(f"| {p['dataset']} | {p['comparison']} | {p['positive_seeds']}/{p['tied_seeds']}/{p['negative_seeds']} | {value} | {p['all_positive']} |")
    lines+=['','次要联合比较T3b−原始F1_linear（同时改变FFN与L，不作为单独L贡献）：']
    for p in s['secondary_comparisons']:
        if p['complete']:lines.append(f"- {p['dataset']}: meanΔWF1={p['weighted_f1']['mean_pp']:+.4f}pp，正/平/负={p['positive_seeds']}/{p['tied_seeds']}/{p['negative_seeds']}。")
    lines+=['','## 训练类别计数与实际权重','', '| 数据集 | 设置 | seed | rho | counts | weights | max/min |','|---|---|---:|---:|---|---|---:|']
    for r in s['runs']:
        if r['state']!='completed':continue
        w=r['class_weight_statistics'];vector='none' if w['vector'] is None else ', '.join(f'{x:.6f}' for x in w['vector'])
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {w['power']} | {w['class_counts']} | {vector} | {w['max_min_ratio']:.6f} |")
    lines+=['','## MELD：neutral / fear / disgust / sadness 与 ACC','',
'| 设置 | seed | neutral F1 | fear F1 | disgust F1 | sadness F1 | ACC |','|---|---:|---:|---:|---:|---:|---:|']
    for r in s['reference_runs']+s['runs']:
        if r['dataset']!='meld' or r['state']!='completed':continue
        values={k:v for k,v in zip(r['classes'],r['class_f1'])}
        lines.append(f"| {r['variant']} | {r['seed']} | "+' | '.join(f'{values[k]*100:.2f}' for k in FOCUS)+f" | {r['accuracy']*100:.2f} |")
    lines+=['','| 设置 | neutral mean±SD | fear mean±SD | disgust mean±SD | sadness mean±SD | ACC mean±SD |','|---|---:|---:|---:|---:|---:|']
    for variant in VARIANTS:
        g=next(g for g in s['groups'] if g['dataset']=='meld' and g['variant']==variant)
        if not g['complete']:continue
        stats={x['class_name']:x for x in s['class_f1_statistics'] if x['dataset']=='meld' and x['variant']==variant}
        vals=[f"{stats[k]['mean']*100:.2f}±{stats[k]['sd']*100:.2f}" for k in FOCUS]
        vals.append(f"{g['accuracy']['mean']*100:.2f}±{g['accuracy']['sd']*100:.2f}")
        lines.append('| '+variant+' | '+' | '.join(vals)+' |')
    for dataset in ('iemocap','meld'):
        done=[r for r in s['reference_runs']+s['runs'] if r['dataset']==dataset and r['state']=='completed']
        if not done:continue
        lines+=['',f'## {dataset}完整逐类F1 mean±sample SD (%)','', '| 设置 | '+' | '.join(done[0]['classes'])+' |','|---|'+'---:|'*len(done[0]['classes'])]
        for variant in VARIANTS:
            stats=[x for x in s['class_f1_statistics'] if x['dataset']==dataset and x['variant']==variant]
            if stats and all(x['complete'] for x in stats):lines.append('| '+variant+' | '+' | '.join(f"{x['mean']*100:.2f}±{x['sd']*100:.2f}" for x in stats)+' |')
    lines+=['','单种子反转与失败均保留；小差值或三次同号不能直接视为显著性证据。权重/独立FFN是否有效只按实际结果判断，不提前称其能改善少数类或泛化。']
    return '\n'.join(lines)+'\n'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    script="""import json
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text());assert s['state'] in ('completed','failed')
a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
m=Path(MANIFEST).read_text();fit=Path(FITIDS).read_text()
normalization={'manifest_text':m,'fit_ids_text':fit,'statistics':{d:Path(v['normalization_path']).read_text() for d,v in DATASETS.items()}}
print(json.dumps({'state':s,'artifacts':a,'normalization':normalization,'reference_sha256':__import__('hashlib').sha256(Path(REFERENCE).read_bytes()).hexdigest()}))
""".replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES)).replace('MANIFEST',repr(plan['normalization_manifest'])).replace('FITIDS',repr(plan['normalization_fit_ids_file'])).replace('DATASETS',repr(plan['datasets'])).replace('REFERENCE',repr(plan['raw_reference_snapshot']))
    result=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=script,text=True,capture_output=True,check=True)
    payload=json.loads(result.stdout);assert payload['reference_sha256']==plan['raw_reference_sha256']
    summary=collect_payload(plan,payload['state'],payload['artifacts']);root=REPO/'results/dialogue_css_power_ffn_20261210';root.mkdir(parents=True,exist_ok=True)
    for name,value in [('final_state.json',payload['state']),('summary.json',summary),('reference_runs.json',summary['reference_runs'])]:
        (root/name).write_text(json.dumps(value,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    norm=root/'normalization';norm.mkdir(exist_ok=True)
    assert hashlib.sha256(payload['normalization']['manifest_text'].encode()).hexdigest()==plan['normalization_manifest_sha256']
    assert hashlib.sha256(payload['normalization']['fit_ids_text'].encode()).hexdigest()==plan['normalization_fit_ids_file_sha256']
    (norm/'original_manifest.json').write_text(payload['normalization']['manifest_text']);(norm/'fit_ids.json').write_text(payload['normalization']['fit_ids_text'])
    for dataset,raw in payload['normalization']['statistics'].items():
        assert hashlib.sha256(raw.encode()).hexdigest()==plan['datasets'][dataset]['normalization_sha256'];(norm/f'{dataset}.json').write_text(raw)
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
