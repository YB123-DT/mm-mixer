"""Collect every staged control and preserve paired-seed reversals and preprocessing evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
PARAMETER_DELTAS={'Z1':0,'Z2':0,'Z3':0,'Z4':0,'M16':270,'M256':4590,
                  'L_qkv':786432,'L_gate':3076,'L_output':524288,'L_full':1315844}


def load_queue():
    spec=importlib.util.spec_from_file_location('extended_queue',HERE/'run_grid.py')
    queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue);return queue


def summarize(rows,seeds,variants):
    """A negative seed stays negative; incomplete triplets have no three-seed SD."""
    index={(r['dataset'],r['variant'],r['seed']):r for r in rows}
    assert len(index)==len(rows)
    groups=[];pairs=[]
    for dataset in ('iemocap','meld'):
        for variant in variants:
            completed=[index[(dataset,variant,s)] for s in seeds
                       if (dataset,variant,s) in index and index[(dataset,variant,s)]['state']=='completed']
            complete=len(completed)==len(seeds)==3
            group=dict(dataset=dataset,variant=variant,n=len(completed),complete=complete)
            for metric in ('weighted_f1','accuracy'):
                values=[r[metric] for r in completed]
                group[metric]=dict(mean=statistics.mean(values) if complete else None,
                                   sd=statistics.stdev(values) if complete else None)
            groups.append(group)
        for left,right in ((variant,'F0') for variant in variants if variant!='F0'):
            entries=[]
            for seed in seeds:
                a,b=index.get((dataset,left,seed)),index.get((dataset,right,seed))
                if a and b and a['state']==b['state']=='completed':
                    entries.append(dict(seed=seed,weighted_f1_pp=100*(a['weighted_f1']-b['weighted_f1']),
                                        accuracy_pp=100*(a['accuracy']-b['accuracy'])))
            complete=len(entries)==len(seeds)==3
            wf1=[r['weighted_f1_pp'] for r in entries]
            pair=dict(dataset=dataset,comparison=f'{left}-{right}',n=len(entries),complete=complete,
                      per_seed=entries,positive_seeds=sum(v>0 for v in wf1),
                      tied_seeds=sum(v==0 for v in wf1),negative_seeds=sum(v<0 for v in wf1),
                      all_positive=complete and all(v>0 for v in wf1))
            for metric in ('weighted_f1','accuracy'):
                values=[r[metric+'_pp'] for r in entries]
                pair[metric]=dict(mean_pp=statistics.mean(values) if complete else None,
                                  sd_pp=statistics.stdev(values) if complete else None,
                                  positive_seeds=sum(v>0 for v in values),
                                  tied_seeds=sum(v==0 for v in values),negative_seeds=sum(v<0 for v in values))
            pairs.append(pair)
    return groups,pairs


def collect_payload(plan,state,artifacts):
    queue=load_queue();assert state['state'] in ('completed','failed') and state['plan']==plan
    assert set(state['jobs'])=={j['id'] for j in queue.make_jobs(plan)}
    assert all(j['state'] in queue.TERMINAL for j in state['jobs'].values())
    rows=[]
    for name,job in state['jobs'].items():
        row={key:job[key] for key in ('id','dataset','variant','seed','stage','state','fusion_mode','classifier_head',
                                     'static_groups','temporal_sharing','normalization_modalities','dim','lr','epochs','batch_size')}
        if job['state']=='completed':
            files=artifacts[name];cfg=files['config.json'];proof=files['verification.json']
            queue.validate_result(plan,job,proof,cfg);assert cfg['source_commit']==state['source_commit']
            assert len(files['history.json'])==job['epochs'] and proof['selected']==files['best_test_metrics.json']
            peak=max(files['history.json'],key=lambda x:x['weighted_f1'])
            assert peak['epoch']==proof['selected']['epoch'] and peak['weighted_f1']==proof['selected']['weighted_f1']
            row.update(files['best_test_metrics.json'],classes=cfg['classes'],parameter_count=cfg['parameter_count'])
        else:row['failure']=job.get('failure','see remote log')
        rows.append(row)
    groups,pairs=summarize(rows,plan['seeds'],tuple(plan['variants']))
    index={(r['dataset'],r['variant'],r['seed']):r for r in rows};checks=[]
    for dataset in ('iemocap','meld'):
        for seed in plan['seeds']:
            baseline=index[(dataset,'F0',seed)]
            for variant,expected in PARAMETER_DELTAS.items():
                if variant not in plan['variants']:continue
                row=index[(dataset,variant,seed)]
                if row['state']==baseline['state']=='completed':
                    actual=row['parameter_count']-baseline['parameter_count']
                    assert actual==expected, f'parameter delta mismatch {dataset}/{variant}/{seed}: {actual}!={expected}'
                    checks.append(dict(dataset=dataset,variant=variant,seed=seed,added_parameters=actual))
    historical=[]
    for dataset in ('iemocap','meld'):
        for seed in plan['seeds']:
            row=index[(dataset,'F0',seed)]
            path=REPO/'results/dialogue_css_clean_matrix_20261210/runs'/f'{dataset}_C1_seed{seed}/best_test_metrics.json'
            if row['state']=='completed' and path.exists():
                reference=json.loads(path.read_text())
                historical.append(dict(dataset=dataset,seed=seed,reference=str(path.relative_to(REPO)),
                    exact_metrics=all(row[k]==reference[k] for k in ('epoch','weighted_f1','accuracy','macro_f1','class_f1')),
                    delta_wf1_pp=100*(row['weighted_f1']-reference['weighted_f1']),delta_acc_pp=100*(row['accuracy']-reference['accuracy'])))
    return dict(runs=rows,groups=groups,paired_comparisons=pairs,parameter_checks=checks,
                historical_f0_checks=historical,seeds=plan['seeds'],variants=list(plan['variants']),
                standard_deviation='sample standard deviation, ddof=1')


def render_report(summary):
    lines=['# 融合、标准化、Signed分组与L参数共享实验','',
           '以Clean C1为共同参考F0，固定seeds=[0,1,42]。先完成融合/标准化，再Signed分组，再L参数独立化；阶段只按完成与核验放行，不按效果正负筛选。所有运行从头训练，失败/blocked均保留。','',
           'IEMOCAP原CSS Train120段/5810句、Test31段/1623句；MELD训练仍保持Train+Dev合并1152段/11098句、Test280段/2610句。固定D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、AdamW weight decay1e-4、无类别权重主CE；关闭所有辅助头/辅助CE/Entropy。L使用原Clean C1升级版，除对应L控制外不变。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine eta_min0，严格test WF1提高选轮、同分取首次。','',
           'F0：加权求和+256→C；F1：直接concat+768→256→C；F2：加权concat+同MLP；F1_linear：直接concat+768→C。MLP使用LN/GELU/dropout0.5，拼接前按可用性mask，LN后再次屏蔽缺失256维区块。F1/F2与F0头容量不同；F1_linear提供线性头对照，不能把MLP收益全归因为聚合方式。','',
           'Z1/Z2/Z3/Z4分别标准化A/V/AV/TAV；只用锁定训练侧ID拟合population std，排除原始物理缺失向量。MELD优化仍合并Train+Dev，但统计默认仅官方Train9989句，不含官方Dev或Test。原始physical availability在Z-score前保存并随batch传递，即使标准化后真实存在向量变成全零也仍判为存在。统计文件、ID范围与SHA另存normalization目录。','',
           'M16/M256为Signed Static M的16组/逐通道矩阵，不使用softmax；原3×3矩阵复制到各组。L_qkv/L_gate/L_output分别只独立对应模态参数，L_full还独立Norm；由共享参数复制初始化，保留原多尺度衰减。没有同时独立D轴FFN，也未组合这些不同改动。','',
           '## 每个种子','',
           '| 数据集 | 设置 | seed | 状态 | 最佳轮 | WF1 (%) | ACC (%) | 参数量 |',
           '|---|---|---:|---|---:|---:|---:|---:|']
    for r in summary['runs']:
        tail=f"{r['epoch']} | {r['weighted_f1']*100:.2f} | {r['accuracy']*100:.2f} | {r['parameter_count']:,}" if r['state']=='completed' else '— | — | — | —'
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {r['state']} | {tail} |")
    lines+=['','## 完整三种子的均值与样本SD','',
            '| 数据集 | 设置 | 完成 | WF1 mean±SD (%) | ACC mean±SD (%) |','|---|---|---:|---:|---:|']
    for g in summary['groups']:
        fmt=lambda k:f"{g[k]['mean']*100:.2f}±{g[k]['sd']*100:.2f}" if g['complete'] else '—'
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['n']}/3 | {fmt('weighted_f1')} | {fmt('accuracy')} |")
    lines+=['','只有三组均完成核验才计算mean±SD，SD为样本标准差ddof=1。','',
            '## 同种子相对F0差值','',
            '| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) |','|---|---|---:|---:|---:|']
    for p in summary['paired_comparisons']:
        for e in p['per_seed']:lines.append(f"| {p['dataset']} | {p['comparison']} | {e['seed']} | {e['weighted_f1_pp']:+.4f} | {e['accuracy_pp']:+.4f} |")
    lines+=['','| 数据集 | 比较 | WF1正/平/负 | 平均ΔWF1±SD (pp) | 三种子全正 |','|---|---|---|---:|---|']
    for p in summary['paired_comparisons']:
        score=f"{p['weighted_f1']['mean_pp']:+.4f}±{p['weighted_f1']['sd_pp']:.4f}" if p['complete'] else '—'
        lines.append(f"| {p['dataset']} | {p['comparison']} | {p['positive_seeds']}/{p['tied_seeds']}/{p['negative_seeds']} | {score} | {p['all_positive']} |")
    lines+=['','## F0与历史Clean C1核对','']
    for c in summary['historical_f0_checks']:
        lines.append(f"- {c['dataset']} seed{c['seed']}: exact_metrics={c['exact_metrics']}，ΔWF1={c['delta_wf1_pp']:+.8f}pp，ΔACC={c['delta_acc_pp']:+.8f}pp。")
    for dataset in ('iemocap','meld'):
        completed=[r for r in summary['runs'] if r['dataset']==dataset and r['state']=='completed']
        if not completed:continue
        lines+=['',f'## {dataset}逐类F1 (%)','', '| 设置 | seed | '+' | '.join(completed[0]['classes'])+' |','|---|---:|'+'---:|'*len(completed[0]['classes'])]
        for r in completed:lines.append(f"| {r['variant']} | {r['seed']} | "+' | '.join(f'{v*100:.2f}' for v in r['class_f1'])+' |')
    lines+=['','分组矩阵Frobenius范数、组间相似度、相对复制初始化的更新与输出贡献需独立后验诊断；分数相近本身不能证明各组已分化。参数少不等于零过拟合风险，三个同号也不等于统计显著或独立测试集泛化证明。']
    return '\n'.join(lines)+'\n'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    script="""import json
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text())
assert s['state'] in ('completed','failed')
a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
m=json.loads((r/'normalization_manifest.json').read_text())
normalization={'manifest':m,'fit_ids_text':Path(m['fit_ids_file']).read_text(),'statistics':{d:Path(v['path']).read_text() for d,v in m['datasets'].items()}}
print(json.dumps({'state':s,'artifacts':a,'normalization':normalization}))
""".replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES))
    result=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=script,text=True,capture_output=True,check=True)
    payload=json.loads(result.stdout);summary=collect_payload(plan,payload['state'],payload['artifacts'])
    root=REPO/'results/dialogue_css_extended_axes_20261210';root.mkdir(parents=True,exist_ok=True)
    (root/'final_state.json').write_text(json.dumps(payload['state'],indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    normal=root/'normalization';normal.mkdir(exist_ok=True)
    (normal/'manifest.json').write_text(json.dumps(payload['normalization']['manifest'],indent=2)+'\n')
    (normal/'fit_ids.json').write_text(payload['normalization']['fit_ids_text'])
    for dataset,raw in payload['normalization']['statistics'].items():
        assert hashlib.sha256(raw.encode()).hexdigest()==payload['normalization']['manifest']['datasets'][dataset]['sha256']
        (normal/f'{dataset}.json').write_text(raw)
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
