"""Collect all30 clean controls; summarize complete triplets and same-seed differences."""
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
VARIANTS=('C0','C1','C2','C3','C4')
COMPARISONS=(('C1','C0'),('C1','C2'),('C3','C1'),('C4','C1'))


def load_queue():
    spec=importlib.util.spec_from_file_location('clean_queue',HERE/'run_grid.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    return q


def summarize(rows,seeds):
    """A negative seed stays negative; incomplete triplets have no three-seed SD."""
    index={(r['dataset'],r['variant'],r['seed']):r for r in rows}
    assert len(index)==len(rows)
    groups=[];pairs=[]
    for dataset in ('iemocap','meld'):
        for variant in VARIANTS:
            completed=[index[(dataset,variant,s)] for s in seeds
                       if (dataset,variant,s) in index and index[(dataset,variant,s)]['state']=='completed']
            complete=len(completed)==len(seeds)==3
            group=dict(dataset=dataset,variant=variant,n=len(completed),complete=complete)
            for metric in ('weighted_f1','accuracy'):
                values=[r[metric] for r in completed]
                group[metric]=dict(mean=statistics.mean(values) if complete else None,
                                   sd=statistics.stdev(values) if complete else None)
            groups.append(group)
        for left,right in COMPARISONS:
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
    q=load_queue();assert state['state'] in ('completed','failed') and state['plan']==plan
    jobs=q.make_jobs(plan);assert set(state['jobs'])=={j['id'] for j in jobs}
    assert all(j['state'] in q.TERMINAL for j in state['jobs'].values())
    rows=[]
    for name,job in state['jobs'].items():
        row={k:job[k] for k in ('id','dataset','variant','seed','state','policy','structure','dynamic_modality','causal','modality_mixing','dim','lr','epochs','batch_size')}
        if job['state']=='completed':
            files=artifacts[name];cfg=files['config.json'];proof=files['verification.json']
            q.validate_result(plan,job,proof,cfg);assert cfg['source_commit']==state['source_commit']
            assert len(files['history.json'])==job['epochs'] and proof['selected']==files['best_test_metrics.json']
            peak=max(files['history.json'],key=lambda x:x['weighted_f1'])
            assert peak['epoch']==proof['selected']['epoch'] and peak['weighted_f1']==proof['selected']['weighted_f1']
            row.update(files['best_test_metrics.json'],classes=cfg['classes'],parameter_count=cfg['parameter_count'])
        else:row['failure']=job.get('failure','see remote log')
        rows.append(row)
    groups,pairs=summarize(rows,plan['seeds'])
    index={(r['dataset'],r['variant'],r['seed']):r for r in rows}
    tiny_checks=[]
    for dataset in ('iemocap','meld'):
        for seed in plan['seeds']:
            base,tiny=index[(dataset,'C1',seed)],index[(dataset,'C3',seed)]
            if base['state']==tiny['state']=='completed':
                delta=tiny['parameter_count']-base['parameter_count']
                assert delta==1234, 'two independent TinyNets must add exactly1234 parameters'
                tiny_checks.append(dict(dataset=dataset,seed=seed,added_parameters=delta))
    return dict(runs=rows,groups=groups,paired_comparisons=pairs,tiny_parameter_checks=tiny_checks,
                standard_deviation='sample standard deviation, ddof=1',seeds=plan['seeds'])


def render_report(summary):
    lines=['# Clean C0–C4三种子对照','',
           '30组独立从头训练，seeds=[0,1,42]。所有组关闭辅助头、辅助CE与Entropy，不保留休眠辅助头。C0原始L+静态Signed M；C1升级L+静态Signed M；C2升级L+无中间M轴更新但保留最终模态聚合；C3升级L+Signed TinyNet Residual M；C4为C1的双向版本。','',
           '原CSS字段10/11不变：IEMOCAP Train120段/5810句、Test31段/1623句；MELD保持Train+Dev合并1152段/11098句、Test280段/2610句。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、无类别权重CE、modality dropout0.1、AdamW weight decay1e-4。辅助系数仍记录0.3但辅助loss恒为0；IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine eta_min0。按严格test WF1提高选轮，同分保留首次。','',
           'C0–C3为因果上下文；C4是非因果模型，允许未来上下文。C4−C1只解释未来上下文的差异，不能将C4当作同协议的因果基线。','',
           '| 数据集 | 模型 | seed | 状态 | 最佳轮 | WF1 (%) | ACC (%) | 总参数量 |',
           '|---|---|---:|---|---:|---:|---:|---:|']
    for r in summary['runs']:
        tail=f"{r['epoch']} | {r['weighted_f1']*100:.2f} | {r['accuracy']*100:.2f} | {r['parameter_count']:,}" if r['state']=='completed' else '— | — | — | —'
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {r['state']} | {tail} |")
    lines+=['','## 三种子均值与样本标准差','',
            '| 数据集 | 模型 | 完成数 | WF1 mean±SD (%) | ACC mean±SD (%) |','|---|---|---:|---:|---:|']
    for g in summary['groups']:
        fmt=lambda metric:f"{g[metric]['mean']*100:.2f}±{g[metric]['sd']*100:.2f}" if g['complete'] else '—'
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['n']}/3 | {fmt('weighted_f1')} | {fmt('accuracy')} |")
    lines+=['','只对完整核验的三种子组计算mean±SD，样本SD使用ddof=1。','',
            '## 同种子配对','',
            'C1−C0：Clean条件下L升级；C1−C2：中间静态M独立贡献；C3−C1：Tiny动态残差相对静态M；C4−C1：未来上下文。所有正负种子保留。','',
            '| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) |','|---|---|---:|---:|---:|']
    for p in summary['paired_comparisons']:
        for e in p['per_seed']:lines.append(f"| {p['dataset']} | {p['comparison']} | {e['seed']} | {e['weighted_f1_pp']:+.3f} | {e['accuracy_pp']:+.3f} |")
    lines+=['','| 数据集 | 比较 | WF1正/平/负种子数 | ΔWF1 mean±SD (pp) | 三种子WF1全正 |','|---|---|---|---:|---|']
    for p in summary['paired_comparisons']:
        score=f"{p['weighted_f1']['mean_pp']:+.3f}±{p['weighted_f1']['sd_pp']:.3f}" if p['complete'] else '—'
        lines.append(f"| {p['dataset']} | {p['comparison']} | {p['positive_seeds']}/{p['tied_seeds']}/{p['negative_seeds']} | {score} | {p['all_positive']} |")
    for dataset in ('iemocap','meld'):
        completed=[r for r in summary['runs'] if r['dataset']==dataset and r['state']=='completed']
        if not completed:continue
        lines+=['',f'## {dataset}逐类F1 (%)','', '| 模型 | seed | '+' | '.join(completed[0]['classes'])+' |','|---|---:|'+'---:|'*len(completed[0]['classes'])]
        for r in completed:lines.append(f"| {r['variant']} | {r['seed']} | "+' | '.join(f'{v*100:.2f}' for v in r['class_f1'])+' |')
    lines+=['','TinyNet每个block独立使用9→32→9（617参数），两层额外1234参数；最后一层零初始化，初始状态与对应Static M严格等价。输入为当前M轴LayerNorm前的RMS、三个两两余弦和可用性，不输入Entropy。W=StaticW+0.1*tanh(TinyNet(p))，保持Signed系数，不使用Softmax，缺失行列屏蔽，Value/残差/最终聚合保持原设计。零末层导致第一步前层梯度为零是预期，后续更新验证另见代码测试。','',
            '所有失败与缺失保留，不自动重跑或挑选seed；不预称TinyNet抗过拟合，参数更少与结构约束是否带来收益由本批结果判断。']
    return '\n'.join(lines)+'\n'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    script="""import json
from pathlib import Path
r=Path(ROOT)
s=json.loads((r/'state.json').read_text())
assert s['state'] in ('completed','failed')
a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':
  a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=s,artifacts=a)))
""".replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES))
    response=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=script,text=True,capture_output=True,check=True)
    payload=json.loads(response.stdout);summary=collect_payload(plan,payload['state'],payload['artifacts'])
    root=REPO/'results/dialogue_css_clean_matrix_20261210';root.mkdir(parents=True,exist_ok=True)
    (root/'final_state.json').write_text(json.dumps(payload['state'],indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
