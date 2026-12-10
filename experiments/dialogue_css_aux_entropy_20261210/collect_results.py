"""Collect all fourteen terminal controls, including failed runs and fresh A4 anchors."""
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
BASE=REPO/'results/dialogue_css_staged_capacity_20261209/runs'


def load_queue():
    spec=importlib.util.spec_from_file_location('entropy_queue',HERE/'run_grid.py')
    queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)
    return queue


def compare_historical_protocol(cfg,baseline):
    for key in ('pickle_sha256','train_dialogue_ids','test_dialogue_ids','classes',
                'class_weight_policy','train_class_counts','class_weights','selection','lr_scheduler'):
        assert cfg[key]==baseline[key], f'historical protocol mismatch: {key}'
    for section in ('model','training'):
        actual,expected=dict(cfg[section]),dict(baseline[section])
        for data in (actual,expected):
            for key in ('auxiliary_supervision','router_entropy','fusion_entropy','output'):
                data.pop(key,None)
            data.setdefault('temporal_modalities','tav')
        assert actual==expected, f'only auxiliary/entropy policy may change in {section}'


def collect_payload(plan,state,artifacts,baselines):
    queue=load_queue()
    assert state['state'] in ('completed','failed') and state['plan']==plan
    assert set(state['jobs'])=={j['id'] for j in queue.make_jobs(plan)}
    assert all(j['state'] in ('completed','failed') for j in state['jobs'].values())
    for dataset,files in baselines.items():
        proof=files['verification.json']
        assert proof['state']=='verified' and proof['fresh_prediction_replay_exact'] and proof['lr_schedule_verified']
        assert proof['epochs']==plan['datasets'][dataset]['epochs']==len(files['history.json'])
        assert proof['selected']==files['best_test_metrics.json']
    rows=[]
    for name,job in state['jobs'].items():
        row={k:job[k] for k in ('id','dataset','variant','policy','state','dim','lr','epochs','batch_size')}
        if job['state']=='completed':
            files=artifacts[name];cfg=files['config.json'];proof=files['verification.json']
            queue.validate_result(plan,job,proof,cfg)
            assert cfg['source_commit']==state['source_commit']
            assert len(files['history.json'])==job['epochs'] and proof['selected']==files['best_test_metrics.json']
            peak=max(files['history.json'],key=lambda x:x['weighted_f1'])
            assert peak['epoch']==proof['selected']['epoch'] and peak['weighted_f1']==proof['selected']['weighted_f1']
            compare_historical_protocol(cfg,baselines[job['dataset']]['config.json'])
            row.update(files['best_test_metrics.json'],classes=cfg['classes'],parameter_count=cfg['parameter_count'])
        else:row['failure']=job.get('failure','see remote log')
        rows.append(row)
    historical_checks={}
    for dataset,base in baselines.items():
        anchor=next(r for r in rows if r['dataset']==dataset and r['variant']=='A4')
        if anchor['state']=='completed':
            historical=base['best_test_metrics.json']
            historical_checks[dataset]=dict(
                source=str((BASE/f'{dataset}_dim_0').relative_to(REPO)),
                delta_wf1_pp=100*(anchor['weighted_f1']-historical['weighted_f1']),
                delta_acc_pp=100*(anchor['accuracy']-historical['accuracy']),
                exact_metrics=all(anchor[k]==historical[k] for k in ('epoch','weighted_f1','accuracy','macro_f1','class_f1')))
        else:historical_checks[dataset]=dict(state='fresh_A4_failed',failure=anchor['failure'])
        for row in (r for r in rows if r['dataset']==dataset):
            for metric,target in (('weighted_f1','delta_wf1_pp'),('accuracy','delta_acc_pp')):
                row[target]=100*(row[metric]-anchor[metric]) if row['state']==anchor['state']=='completed' else None
    return dict(runs=rows,historical_a4_checks=historical_checks)


def render_report(summary):
    lines=['# 辅助监督与熵归因 A0–A6','',
           '14组独立从头训练，seed=2025；所有组保留原CSS字段10/11划分。MELD保持Train+Dev合并的1152段/11098句，Test为280段/2610句；IEMOCAP为120段/5810句训练、31段/1623句测试。没有使用拆分Dev的manifest。','',
           'Run A固定D256、2层、8头、FFN ratio4、dropout0.5、attention dropout0.1、batch32段对话、无类别权重CE、辅助系数0.3、模态dropout0.1、weight decay1e-4、projection辅助头和physical辅助mask。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine T_max=预算、eta_min=0。按既定严格test WF1选轮，同分保留首轮；这是单种子诊断。','',
           '这里仅采用CSS式数据集合与test选轮方向；沿用Run A的无权重CE，未替换成CSS的完整PGM/KL损失。CSS IEMOCAP本身使用类别权重；它的两位小数WF1/ACC并列规则也与本批精确WF1首轮规则不同。','',
           '| 数据集 | 设置 | Aux CE | Router熵 | 聚合熵 | 状态 | 最佳轮 | WF1 (%) | ΔWF1 | ACC (%) | ΔACC | 总参数量 |',
           '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for dataset in ('iemocap','meld'):
        for row in (r for r in summary['runs'] if r['dataset']==dataset):
            policy=row['policy']
            if row['state']=='completed':
                delta=lambda key: '—' if row[key] is None else f'{row[key]:+.2f}'
                tail=f"{row['epoch']} | {row['weighted_f1']*100:.2f} | {delta('delta_wf1_pp')} | {row['accuracy']*100:.2f} | {delta('delta_acc_pp')} | {row['parameter_count']:,}"
            else:tail='— | — | — | — | — | —'
            lines.append(f"| {dataset} | {row['variant']} | {'开' if policy['auxiliary_supervision'] else '关'} | {policy['router_entropy']} | {policy['fusion_entropy']} | {row['state']} | {tail} |")
    lines+=['','Δ为相对本批重新训练的同数据集A4的百分点变化；A4失败时保留其他结果但不生成该数据集Δ。总参数量包含A0保留但不执行、无梯度的辅助头，以使A0/A1主干初始化一致；不同拼接策略的输入宽度及总参数量仍可能不同。','',
            '## 新A4与历史Run A核对','']
    for dataset,check in summary['historical_a4_checks'].items():
        if 'exact_metrics' in check:
            lines.append(f"- {dataset}: ΔWF1={check['delta_wf1_pp']:+.8f}pp，ΔACC={check['delta_acc_pp']:+.8f}pp，完整指标逐项一致={check['exact_metrics']}。")
        else:lines.append(f"- {dataset}: 本批A4失败，不能进行历史一致性核对。")
    for dataset in ('iemocap','meld'):
        completed=[r for r in summary['runs'] if r['dataset']==dataset and r['state']=='completed']
        if not completed:continue
        classes=completed[0]['classes']
        lines+=['',f'## {dataset} 逐类F1 (%)','', '| 设置 | '+' | '.join(classes)+' |','|---|'+'---:|'*len(classes)]
        for row in completed:lines.append('| '+row['variant']+' | '+' | '.join(f'{v*100:.2f}' for v in row['class_f1'])+' |')
    lines+=['','显式偏置只减source模态的detach归一化熵，有效系数softplus(beta)初值1，每个Router与最终聚合分别学习。A5只给Router偏置、聚合无熵；A6只给最终聚合偏置、Router无熵。没有同时叠加拼接。低熵不是正确性的保证，结果只检验该设计假设。失败组保留，不自动重试；小差距不能从单种子推出稳定提升。']
    return '\n'.join(lines)+'\n'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    remote='''import json\nfrom pathlib import Path\nr=Path(ROOT)\ns=json.loads((r/'state.json').read_text())\nassert s['state'] in ('completed','failed')\na={}\nfor name,j in s['jobs'].items():\n if j['state']=='completed':\n  a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}\nprint(json.dumps(dict(state=s,artifacts=a)))\n'''
    remote=remote.replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES))
    response=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=remote,text=True,capture_output=True,check=True)
    payload=json.loads(response.stdout);baselines={d:{name:json.loads((BASE/f'{d}_dim_0'/name).read_text()) for name in FILES} for d in ('iemocap','meld')}
    summary=collect_payload(plan,payload['state'],payload['artifacts'],baselines)
    root=REPO/'results/dialogue_css_aux_entropy_20261210';root.mkdir(parents=True,exist_ok=True)
    (root/'final_state.json').write_text(json.dumps(payload['state'],indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for dataset,files in baselines.items():
        dest=root/'historical_baselines'/dataset;dest.mkdir(parents=True,exist_ok=True)
        for name,value in files.items():(dest/name).write_text(json.dumps(value,indent=2)+'\n')
    for name,files in payload['artifacts'].items():
        dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
    report=render_report(summary);(root/'README.md').write_text(report);print(report)


if __name__=='__main__':main()
