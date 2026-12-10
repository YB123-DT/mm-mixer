"""Collect orthogonal-mechanism runs against the pinned historical F1-linear controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
VARIANTS=('F1_linear','N1','N2','N3','N4','N5_B','N5_C')
COMPARISONS=tuple((v,'F1_linear') for v in VARIANTS[1:])+(('N5_C','N5_B'),)
FOCUS=('neutral','fear','disgust','sadness')


def load_queue():
    spec=importlib.util.spec_from_file_location('causal_conv_queue',HERE/'run_grid.py')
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
                                macro_f1_pp=100*(a['macro_f1']-b['macro_f1']),
                                class_f1_pp={c:100*(x-y) for c,x,y in zip(classes,a['class_f1'],b['class_f1'])}))
    complete=len(entries)==len(seeds)==3
    values=[e['weighted_f1_pp'] for e in entries]
    p=dict(dataset=dataset,comparison=f'{left}-{right}',n=len(entries),complete=complete,per_seed=entries,
           positive_seeds=sum(v>0 for v in values),tied_seeds=sum(v==0 for v in values),negative_seeds=sum(v<0 for v in values),
           all_positive=complete and all(v>0 for v in values))
    for metric in ('weighted_f1','accuracy','macro_f1'):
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
            for metric in ('weighted_f1','accuracy','macro_f1'):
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
    assert set(state['jobs'])=={j['id'] for j in q.make_jobs(plan)}
    assert all(j['state'] in q.TERMINAL for j in state['jobs'].values())
    rows=[]
    for name,j in state['jobs'].items():
        row={k:j[k] for k in ('id','dataset','variant','seed','stage','state','fusion_mode','classifier_head',
                             'static_groups','temporal_sharing','ffn_sharing','temporal_mechanism','speaker_transition','av_classifier_weight_decay','rdrop_alpha','normalization_modalities','class_weight',
                             'class_weight_power','dim','lr','epochs','batch_size')}
        if j['state']=='completed':
            files=artifacts[name];cfg=files['config.json'];proof=files['verification.json']
            q.validate_result(plan,j,proof,cfg)
            assert cfg['source_commit']==state['source_commit'] and proof['selected']==files['best_test_metrics.json']
            history=files['history.json'];peak=max(history,key=lambda r:r['weighted_f1'])
            assert len(history)==j['epochs'] and peak['epoch']==proof['selected']['epoch']
            assert peak['weighted_f1']==proof['selected']['weighted_f1']
            row.update(files['best_test_metrics.json'],classes=cfg['classes'],parameter_count=cfg['parameter_count'])
            assert len(row['class_f1'])==len(row['classes'])
        else:row['failure']=j.get('failure','see remote log')
        rows.append(row)
    references=load_reference(plan);groups,pairs,class_statistics=summarize(rows,references,plan['seeds'])
    index={(r['dataset'],r['variant'],r['seed']):r for r in references+rows};checks=[]
    for r in rows:
        if r['state']!='completed':continue
        base=index[(r['dataset'],'F1_linear',r['seed'])];expected=q.expected_delta(dict(plan['variants'][r['variant']],dataset=r['dataset']))
        assert r['parameter_count']-base['parameter_count']==expected
        checks.append(dict(dataset=r['dataset'],variant=r['variant'],seed=r['seed'],added_parameters=expected))
    return dict(runs=rows,reference_runs=references,groups=groups,paired_comparisons=pairs,
                class_f1_statistics=class_statistics,parameter_checks=checks,seeds=plan['seeds'],
                reference_summary=plan['raw_reference_summary'],reference_sha256=plan['raw_reference_sha256'],
                standard_deviation='sample standard deviation, ddof=1',
                precision_recall='preserved if available in metrics; otherwise separate inference diagnostics, not inferred from F1')


def render_report(s):
    lines=['# F1-linear：N1–N5 独立机制对照','',
           '36组新训练：6变体×2数据集×3seeds[0,1,42]。6条原F1_linear为固定历史参考。所有负结果和失败记录均保留。','',
           '原始CSS、无Z-score/类别权重/Aux/Entropy，Static Signed M、升级共享L和共享FFN、Concat+Linear；D256、2层、dropout0.5、BS32段对话；IEM lr5e-4/100epoch，MELD lr3e-4/50epoch，Cosine。MELD训练仍合并Train+Dev，沿用用户指定strict peak Test WF1选轮。','',
           'N1：6个标量；N2：72/98转移参数；N3：仅分类头A/V切片总AdamW decay0.1；N4：alpha0.3，同模态输入掩码、独立网络dropout的两次前向。N5-B/C各增加394752参数，并按用户公式将Intra也改为严格历史，因此相对原基线含mask变化，不能把差值完全归因于跨模态Inter。','',
           '## 每个种子','',
           '| 数据集 | 设置 | seed | 来源/状态 | 最佳轮 | WF1 (%) | ACC (%) | Macro F1 (%) | 参数量 |',
           '|---|---|---:|---|---:|---:|---:|---:|---:|']
    rows=s['reference_runs']+s['runs']
    for r in rows:
        state='historical reference' if r['variant']=='F1_linear' else r['state']
        tail=f"{r['epoch']} | {r['weighted_f1']*100:.2f} | {r['accuracy']*100:.2f} | {r['macro_f1']*100:.2f} | {r['parameter_count']:,}" if r['state']=='completed' else '— | — | — | — | —'
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {state} | {tail} |")
        if r['state']!='completed':lines.append(f"\n{r['id']}: {r.get('failure','missing')}\n")
    lines+=['','## 完整三种子 mean±sample SD','',
            '| 数据集 | 设置 | 完成 | WF1 (%) | ACC (%) | Macro F1 (%) |','|---|---|---:|---:|---:|---:|']
    for g in s['groups']:
        value=lambda key:f"{g[key]['mean']*100:.2f}±{g[key]['sd']*100:.2f}" if g['complete'] else '—'
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['n']}/3 | {value('weighted_f1')} | {value('accuracy')} | {value('macro_f1')} |")
    lines+=['','SD使用ddof=1；不足三个已核验种子不计算mean±SD。','',
            '## 同种子配对','',
            '| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) | ΔMacro F1 (pp) |','|---|---|---:|---:|---:|---:|']
    for p in s['paired_comparisons']:
        for e in p['per_seed']:
            lines.append(f"| {p['dataset']} | {p['comparison']} | {e['seed']} | {e['weighted_f1_pp']:+.4f} | {e['accuracy_pp']:+.4f} | {e['macro_f1_pp']:+.4f} |")
    lines+=['','| 数据集 | 比较 | WF1正/平/负 | mean ΔWF1±SD (pp) | 三种子全正 |','|---|---|---|---:|---|']
    for p in s['paired_comparisons']:
        value=f"{p['weighted_f1']['mean_pp']:+.4f}±{p['weighted_f1']['sd_pp']:.4f}" if p['complete'] else '—'
        lines.append(f"| {p['dataset']} | {p['comparison']} | {p['positive_seeds']}/{p['tied_seeds']}/{p['negative_seeds']} | {value} | {p['all_positive']} |")
    for dataset in ('iemocap','meld'):
        done=[r for r in rows if r['dataset']==dataset and r['state']=='completed']
        if not done:continue
        names=done[0]['classes']
        lines+=['',f'## {dataset} 每个种子逐类 F1 (%)','',
                '| 设置 | seed | '+' | '.join(names)+' |','|---|---:|'+'---:|'*len(names)]
        for r in done:lines.append(f"| {r['variant']} | {r['seed']} | "+' | '.join(f'{v*100:.2f}' for v in r['class_f1'])+' |')
        lines+=['',f'## {dataset} 逐类 F1 mean±sample SD (%)','',
                '| 设置 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
        for variant in VARIANTS:
            stats=[x for x in s['class_f1_statistics'] if x['dataset']==dataset and x['variant']==variant]
            if stats and all(x['complete'] for x in stats):
                lines.append('| '+variant+' | '+' | '.join(f"{x['mean']*100:.2f}±{x['sd']*100:.2f}" for x in stats)+' |')
        for metric in ('class_precision','class_recall'):
            available=[r for r in done if metric in r]
            if available:
                lines+=['',f'### {dataset} {metric} (%)','', '| 设置 | seed | '+' | '.join(names)+' |','|---|---:|'+'---:|'*len(names)]
                for r in available:lines.append(f"| {r['variant']} | {r['seed']} | "+' | '.join(f'{v*100:.2f}' for v in r[metric])+' |')
    lines+=['','PR：已有训练产物若含逐类Precision/Recall则原样保留；只有F1时不反推PR，另行使用纯推理记录，不在本collector中补算。全部失败、缺失、单种子反转均保留；小差值和三次同号不自动代表统计显著。']
    return '\n'.join(lines)+'\n'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    script="""import json,hashlib
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text());assert s['state'] in ('completed','failed')
a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps({'state':s,'artifacts':a,'reference_sha256':hashlib.sha256(Path(REFERENCE).read_bytes()).hexdigest()}))
""".replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES)).replace('REFERENCE',repr(plan['raw_reference_snapshot']))
    result=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=script,text=True,capture_output=True,check=True)
    payload=json.loads(result.stdout);assert payload['reference_sha256']==plan['raw_reference_sha256']
    summary=collect_payload(plan,payload['state'],payload['artifacts'])
    root=REPO/'results/dialogue_css_mechanisms_20261210';root.mkdir(parents=True,exist_ok=True)
    for name,value in [('final_state.json',payload['state']),('summary.json',summary),('reference_runs.json',summary['reference_runs'])]:
        (root/name).write_text(json.dumps(value,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
