"""Collect early-private FFN runs against the pinned historical F1-linear controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
VARIANTS=('F1_linear','E','S1','T3a')
COMPARISONS=(('E','F1_linear'),('E','S1'),('T3a','E'),('T3a','S1'))
FOCUS=('neutral','fear','disgust','sadness')


def load_queue():
    spec=importlib.util.spec_from_file_location('early_ffn_queue',HERE/'run_grid.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);return q


def load_reference(plan):
    rows=[]
    modes={'F1_linear':'shared','S1':'exit','T3a':'modality'}
    deltas={'F1_linear':0,'S1':1052160,'T3a':2104320}
    assert {r['variant'] for r in plan['reference_summaries']}==set(modes)
    for reference in plan['reference_summaries']:
        path=Path(reference['path'])
        if not path.is_absolute():path=REPO/path
        assert hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256']
        original=json.loads(path.read_text())
        selected=[dict(r,reference_source=reference['path'],reference_sha256=reference['sha256'])
                  for r in original['runs'] if r['variant']==reference['variant']]
        assert len(selected)==6 and {(r['dataset'],r['seed']) for r in selected}=={(d,s) for d in ('iemocap','meld') for s in plan['seeds']}
        for r in selected:
            assert r['state']=='completed'
            assert r['fusion_mode']=='concat' and r['classifier_head']=='linear' and not r['normalization_modalities']
            assert r['temporal_sharing']=='shared' and r['static_groups']==1
            assert r.get('ffn_sharing','shared')==modes[r['variant']]
            assert not r.get('class_weight',False) and r.get('class_weight_power') is None
            assert r['classes']==plan['datasets'][r['dataset']]['classes']
            assert r['parameter_count']==plan['datasets'][r['dataset']]['reference_parameter_count']+deltas[r['variant']]
        rows.extend(selected)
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


def factorial_effects(rows,references,seeds):
    index={(r['dataset'],r['variant'],r['seed']):r for r in references+rows};results=[]
    for dataset in ('iemocap','meld'):
        entries=[]
        for seed in seeds:
            cells={v:index.get((dataset,v,seed)) for v in VARIANTS}
            if not all(r and r['state']=='completed' for r in cells.values()):continue
            entry={'seed':seed}
            for metric in ('weighted_f1','accuracy','macro_f1'):
                entry[metric+'_pp']=100*(cells['T3a'][metric]-cells['E'][metric]-cells['S1'][metric]+cells['F1_linear'][metric])
            names=cells['E']['classes']
            assert all(r['classes']==names for r in cells.values())
            entry['class_f1_pp']={name:100*(cells['T3a']['class_f1'][i]-cells['E']['class_f1'][i]-cells['S1']['class_f1'][i]+cells['F1_linear']['class_f1'][i]) for i,name in enumerate(names)}
            entries.append(entry)
        complete=len(entries)==len(seeds)==3
        result=dict(dataset=dataset,comparison='T3a-E-S1+F1_linear',n=len(entries),complete=complete,per_seed=entries)
        for metric in ('weighted_f1','accuracy','macro_f1'):
            values=[e[metric+'_pp'] for e in entries]
            result[metric]=dict(mean_pp=statistics.mean(values) if complete else None,sd_pp=statistics.stdev(values) if complete else None,
                                positive_seeds=sum(v>0 for v in values),tied_seeds=sum(v==0 for v in values),negative_seeds=sum(v<0 for v in values))
        result['class_f1_statistics']={name:dict(mean_pp=statistics.mean([e['class_f1_pp'][name] for e in entries]) if complete else None,
                                                sd_pp=statistics.stdev([e['class_f1_pp'][name] for e in entries]) if complete else None)
                                       for name in (entries[0]['class_f1_pp'] if entries else [])}
        results.append(result)
    return results


def collect_payload(plan,state,artifacts):
    q=load_queue();assert state['state'] in ('completed','failed') and state['plan']==plan
    assert set(state['jobs'])=={j['id'] for j in q.make_jobs(plan)}
    assert all(j['state'] in q.TERMINAL for j in state['jobs'].values())
    rows=[]
    for name,j in state['jobs'].items():
        row={k:j[k] for k in ('id','dataset','variant','seed','stage','state','fusion_mode','classifier_head',
                             'static_groups','temporal_sharing','ffn_sharing','normalization_modalities','class_weight',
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
        base=index[(r['dataset'],'F1_linear',r['seed'])];expected=plan['variants'][r['variant']]['parameter_delta']
        assert r['parameter_count']-base['parameter_count']==expected
        checks.append(dict(dataset=r['dataset'],variant=r['variant'],seed=r['seed'],added_parameters=expected))
    return dict(runs=rows,reference_runs=references,groups=groups,paired_comparisons=pairs,
                factorial_interactions=factorial_effects(rows,references,plan['seeds']),
                class_f1_statistics=class_statistics,parameter_checks=checks,seeds=plan['seeds'],
                reference_summaries=plan['reference_summaries'],
                standard_deviation='sample standard deviation, ddof=1',
                precision_recall='preserved if available in metrics; otherwise separate inference diagnostics, not inferred from F1')


def render_report(s):
    lines=['# F1-linear：早期分模态 FFN 与 2×2 放置对照','',
           '6组新训练：E仅早期Block使用模态独立FFN（含对应Pre-LN），两个数据集各seeds=[0,1,42]，共450epochs。另列18条SHA固定的历史参考：F1_linear均共享，S1仅出口私有，T3a两处均私有；组成早期私有×出口私有的2×2放置矩阵，不重训旧组。','',
           '所有新实验保持原始CSS输入、concat768→C、L Upgrade但跨模态共享QKV等时间变换、Static Signed M G1、因果上下文、无Aux/Entropy/类别权重/Z-score。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮；MELD LR3e-4/50轮，优化仍合并Train+Dev，不拆分。沿用test WF1严格提高选轮，同分保留首次。','',
           '6组同stage可并行，仅按完成和核验记录状态。E与S1均增加1,052,160参数，可做同容量位置比较；T3a增加2,104,320参数。不同历史批次的结构对照和双差不证明因果机制。','',
           '## 每个种子','',
           '| 数据集 | 设置 | seed | 来源/状态 | 最佳轮 | WF1 (%) | ACC (%) | Macro F1 (%) | 参数量 |',
           '|---|---|---:|---|---:|---:|---:|---:|---:|']
    rows=s['reference_runs']+s['runs']
    for r in rows:
        state='historical reference' if r['variant']!='E' else r['state']
        tail=f"{r['epoch']} | {r['weighted_f1']*100:.2f} | {r['accuracy']*100:.2f} | {r['macro_f1']*100:.2f} | {r['parameter_count']:,}" if r['state']=='completed' else '— | — | — | — | —'
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {state} | {tail} |")
        if r['state']!='completed':lines.append(f"\n{r['id']}: {r.get('failure','missing')}\n")
    lines+=['','## 完整三种子 mean±sample SD','',
            '| 数据集 | 设置 | 完成 | WF1 (%) | ACC (%) | Macro F1 (%) |','|---|---|---:|---:|---:|---:|']
    for g in s['groups']:
        value=lambda key:f"{g[key]['mean']*100:.2f}±{g[key]['sd']*100:.2f}" if g['complete'] else '—'
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['n']}/3 | {value('weighted_f1')} | {value('accuracy')} | {value('macro_f1')} |")
    lines+=['','SD使用ddof=1；不足三个已核验种子不计算mean±SD。','',
            '## 同种子配对：早期、出口与全私有 FFN','',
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
    lines+=['','## 2×2 双差：T3a−E−S1+F1_linear','',
            '此双差描述两处私有FFN的组合效应，不作为因果机制结论。正、负与单种子反转均保留。','',
            '| 数据集 | seed | ΔΔWF1 (pp) | ΔΔACC (pp) | ΔΔMacro F1 (pp) |','|---|---:|---:|---:|---:|']
    for p in s['factorial_interactions']:
        for e in p['per_seed']:
            lines.append(f"| {p['dataset']} | {e['seed']} | {e['weighted_f1_pp']:+.4f} | {e['accuracy_pp']:+.4f} | {e['macro_f1_pp']:+.4f} |")
        if p['complete']:
            lines.append(f"\n{p['dataset']} 双差WF1 mean±sample SD: {p['weighted_f1']['mean_pp']:+.4f}±{p['weighted_f1']['sd_pp']:.4f}pp；正/平/负={p['weighted_f1']['positive_seeds']}/{p['weighted_f1']['tied_seeds']}/{p['weighted_f1']['negative_seeds']}。")
    lines+=['','PR：已有训练产物若含逐类Precision/Recall则原样保留；只有F1时不反推PR，由独立的纯推理input_diagnostics另行记录。全部失败、缺失、单种子反转均保留；小差值和三次同号不自动代表统计显著。']
    return '\n'.join(lines)+'\n'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    script="""import json,hashlib
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text());assert s['state'] in ('completed','failed')
a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps({'state':s,'artifacts':a,'reference_sha256':{r['variant']:hashlib.sha256(Path(r['snapshot']).read_bytes()).hexdigest() for r in REFERENCES}}))
""".replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES)).replace('REFERENCES',repr(plan['reference_summaries']))
    result=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=script,text=True,capture_output=True,check=True)
    payload=json.loads(result.stdout);assert payload['reference_sha256']=={r['variant']:r['sha256'] for r in plan['reference_summaries']}
    summary=collect_payload(plan,payload['state'],payload['artifacts'])
    root=REPO/'results/dialogue_css_early_calibration_20261210';root.mkdir(parents=True,exist_ok=True)
    for name,value in [('final_state.json',payload['state']),('summary.json',summary),('reference_runs.json',summary['reference_runs'])]:
        (root/name).write_text(json.dumps(value,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
