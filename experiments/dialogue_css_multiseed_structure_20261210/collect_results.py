"""Collect all36 controls; summarize complete triplets and same-seed differences."""
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
VARIANTS=('A4','A0','A1','static_m','L_upgrade','M_upgrade')
COMPARISONS=(('A4','A0'),('A4','A1'),('A4','static_m'),('L_upgrade','A4'),('M_upgrade','A4'))


def load_queue():
    spec=importlib.util.spec_from_file_location('structure_queue',HERE/'run_grid.py')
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
        row={k:job[k] for k in ('id','dataset','variant','seed','stage','state','policy','structure','dynamic_modality','dim','lr','epochs','batch_size')}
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
    ablations=[p for p in pairs if p['comparison'] in ('A4-A0','A4-A1','A4-static_m')]
    positivity=dict(expected_pairs=18,observed_pairs=sum(p['n'] for p in ablations),
                    positive_pairs=sum(p['positive_seeds'] for p in ablations),
                    tied_pairs=sum(p['tied_seeds'] for p in ablations),
                    negative_pairs=sum(p['negative_seeds'] for p in ablations),
                    all_positive=all(p['all_positive'] for p in ablations))
    return dict(runs=rows,groups=groups,paired_comparisons=pairs,baseline_positivity=positivity,
                standard_deviation='sample standard deviation, ddof=1',seeds=plan['seeds'])


def render_report(summary):
    lines=['# 三种子基线与独立L/M升级','',
           '固定seeds=[0,1,42]，每个模型/数据集均独立从头训练，不复用seed2025。先完成24组A4/A0/A1/static_m，再启动12组L_upgrade/M_upgrade；阶段门槛只看完成和核验，不以消融是否全正为条件。失败基线会阻止后续升级并保留原因，不自动重试。','',
           '原CSS字段10/11划分不变：IEMOCAP Train120段/5810句、Test31段/1623句；MELD保留Train+Dev合并1152段/11098句、Test280段/2610句。两个数据集均固定D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、无类别权重CE、辅助系数0.3、模态dropout0.1、projection辅助头与physical辅助mask、AdamW weight decay1e-4。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮；Cosine T_max=预算、eta_min=0，按严格test WF1提高选轮、同分保留首次。','',
           'A4保留辅助CE及Router/聚合两处拼接熵；A0关闭辅助CE和两处熵，保留休眠辅助头；A1保留辅助CE但无熵；static_m只把动态路由替换为已有signed Linear(3,3)，不经过softmax。L_upgrade与M_upgrade分别对照A4，不叠加。','',
           '## 每个种子的分数','',
           '| 数据集 | 模型 | seed | 状态 | 最佳轮 | WF1 (%) | ACC (%) | 总参数量 |',
           '|---|---|---:|---|---:|---:|---:|---:|']
    for r in summary['runs']:
        tail=f"{r['epoch']} | {r['weighted_f1']*100:.2f} | {r['accuracy']*100:.2f} | {r['parameter_count']:,}" if r['state']=='completed' else '— | — | — | —'
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['seed']} | {r['state']} | {tail} |")
    lines+=['','## 完整三种子的均值与样本标准差','',
            '只在三组全部完成且核验通过时计算mean±SD，SD使用ddof=1；缺失/失败不冒充三种子结果。','',
            '| 数据集 | 模型 | 完成数 | WF1 mean±SD (%) | ACC mean±SD (%) |','|---|---|---:|---:|---:|']
    for g in summary['groups']:
        fmt=lambda metric:f"{g[metric]['mean']*100:.2f}±{g[metric]['sd']*100:.2f}" if g['complete'] else '—'
        lines.append(f"| {g['dataset']} | {g['variant']} | {g['n']}/3 | {fmt('weighted_f1')} | {fmt('accuracy')} |")
    lines+=['','## 同种子配对差值','',
            'A4−A0/A1/static_m正值表示原架构更好；L_upgrade/M_upgrade−A4正值表示对应升级更好。下面逐种子展开，不能用均值掩盖反转。','',
            '| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) |','|---|---|---:|---:|---:|']
    for p in summary['paired_comparisons']:
        for entry in p['per_seed']:
            lines.append(f"| {p['dataset']} | {p['comparison']} | {entry['seed']} | {entry['weighted_f1_pp']:+.3f} | {entry['accuracy_pp']:+.3f} |")
    lines+=['','| 数据集 | 比较 | WF1正/平/负种子数 | ΔWF1 mean±SD (pp) | 三种子WF1全正 |',
            '|---|---|---|---:|---|']
    for p in summary['paired_comparisons']:
        score=f"{p['weighted_f1']['mean_pp']:+.3f}±{p['weighted_f1']['sd_pp']:.3f}" if p['complete'] else '—'
        lines.append(f"| {p['dataset']} | {p['comparison']} | {p['positive_seeds']}/{p['tied_seeds']}/{p['negative_seeds']} | {score} | {p['all_positive']} |")
    b=summary['baseline_positivity']
    lines+=['',f"基线消融跨两数据集共18个同种子WF1比较：完成{b['observed_pairs']}，正{b['positive_pairs']}，平{b['tied_pairs']}，负{b['negative_pairs']}；全部18项均正={b['all_positive']}。"]
    for dataset in ('iemocap','meld'):
        complete=[r for r in summary['runs'] if r['dataset']==dataset and r['state']=='completed']
        if not complete:continue
        lines+=['',f'## {dataset} 逐类F1 (%)','',
                '| 模型 | seed | '+' | '.join(complete[0]['classes'])+' |','|---|---:|'+'---:|'*len(complete[0]['classes'])]
        for r in complete:lines.append(f"| {r['variant']} | {r['seed']} | "+' | '.join(f'{v*100:.2f}' for v in r['class_f1'])+' |')
    lines+=['','A0总参数包含不执行、无梯度的辅助头，用于使A0/A1主路初始化一致。不同熵输入宽度和静态M会改变参数量/随机初始化；均值或三次同号不等于显著性或独立测试集泛化证明。所有预定运行及失败保留。']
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
    root=REPO/'results/dialogue_css_multiseed_structure_20261210';root.mkdir(parents=True,exist_ok=True)
    (root/'final_state.json').write_text(json.dumps(payload['state'],indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
