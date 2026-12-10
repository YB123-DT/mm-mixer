"""Collect the six terminal L-axis ablations and compare verified frozen baselines."""
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
BASE=REPO/'results/dialogue_css_staged_capacity_20261209/runs'


def read_files(root):
    return {name:json.loads((root/name).read_text()) for name in FILES}


def compare_baseline(cfg,baseline):
    for key in ('pickle_sha256','train_dialogue_ids','test_dialogue_ids','classes',
                'class_weight_policy','train_class_counts','class_weights','parameter_count','selection','lr_scheduler'):
        assert cfg[key]==baseline[key], f'baseline mismatch: {key}'
    model=dict(cfg['model']);model['temporal_modalities']='tav'
    base_model=dict(baseline['model']);base_model.setdefault('temporal_modalities','tav')
    assert model==base_model, 'only temporal_modalities may change in model'
    training=dict(cfg['training']);base_training=dict(baseline['training'])
    for data in (training,base_training):
        data.pop('output');data['temporal_modalities']='tav'
    assert training==base_training, 'training protocol differs from baseline'


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    spec=importlib.util.spec_from_file_location('temporal_queue',HERE/'run_grid.py')
    queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)
    remote='''import json\nfrom pathlib import Path\nr=Path(ROOT)\ns=json.loads((r/'state.json').read_text())\nassert s['state'] in ('completed','failed')\nassert len(s['jobs'])==6 and all(j['state'] in ('completed','failed') for j in s['jobs'].values())\na={}\nfor name,j in s['jobs'].items():\n if j['state']=='completed':\n  a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}\nprint(json.dumps(dict(state=s,artifacts=a)))\n'''
    remote=remote.replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES))
    response=subprocess.run(['ssh','biggpu',plan['python'],'-'],input=remote,text=True,capture_output=True,check=True)
    payload=json.loads(response.stdout);state=payload['state'];assert state['plan']==plan
    assert set(state['jobs'])=={j['id'] for j in queue.make_jobs(plan)}
    root=REPO/'results/dialogue_css_temporal_modalities_20261210';root.mkdir(parents=True,exist_ok=True)
    (root/'final_state.json').write_text(json.dumps(state,indent=2)+'\n')
    baselines={d:read_files(BASE/f'{d}_dim_0') for d in ('iemocap','meld')};rows=[]
    for dataset,files in baselines.items():
        cfg,check=files['config.json'],files['verification.json']
        assert check['state']=='verified' and check['fresh_prediction_replay_exact'] and check['lr_schedule_verified']
        assert check['epochs']==plan['datasets'][dataset]['epochs']
        assert len(files['history.json'])==check['epochs'] and check['selected']==files['best_test_metrics.json']
        row=dict(id=f'{dataset}_baseline',dataset=dataset,variant='Run A (TAV)',temporal_modalities='tav',state='completed',
                 parameter_count=cfg['parameter_count'],classes=cfg['classes'],delta_wf1_pp=0.,delta_acc_pp=0.,
                 source=str((BASE/f'{dataset}_dim_0').relative_to(REPO)),**files['best_test_metrics.json']);rows.append(row)
        dest=root/'baselines'/dataset;dest.mkdir(parents=True,exist_ok=True)
        for name,value in files.items():(dest/name).write_text(json.dumps(value,indent=2)+'\n')
    for name,job in state['jobs'].items():
        row={k:job[k] for k in ('id','dataset','variant','temporal_modalities','state','dim','lr','epochs','batch_size')}
        if job['state']=='completed':
            files=payload['artifacts'][name];cfg=files['config.json'];check=files['verification.json']
            queue.validate_result(plan,job,check,cfg);assert cfg['source_commit']==state['source_commit']
            assert len(files['history.json'])==job['epochs'] and check['selected']==files['best_test_metrics.json']
            base=baselines[job['dataset']];compare_baseline(cfg,base['config.json'])
            row.update(files['best_test_metrics.json'],classes=cfg['classes'],parameter_count=cfg['parameter_count'])
            for metric,out in (('weighted_f1','delta_wf1_pp'),('accuracy','delta_acc_pp')):
                row[out]=100*(row[metric]-base['best_test_metrics.json'][metric])
            dest=root/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
            for filename,value in files.items():(dest/filename).write_text(json.dumps(value,indent=2)+'\n')
        else:row['failure']=job.get('failure','see remote logs')
        rows.append(row)
    (root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    lines=['# 分模态 L 轴消融','',
           '六组独立重训，seed=2025；沿用最佳 Run A，D=256、2层、dropout=0.5，batch=32段对话。IEMOCAP LR=5e-4/100轮，MELD LR=3e-4/50轮，Cosine、无类别权重、辅助权重0.3、模态dropout0.1、physical辅助mask和projection辅助上下文均固定。按用户指定的test WF1选轮；这是单种子诊断，不是独立测试集泛化结论。','',
           '基线复用已完成的staged capacity dim_0，不新增基线训练。配置逐项核对仅temporal_modalities变化，参数量与基线一致；原始配置、逐轮历史、逐类F1和独立重载预测核验均归档。Δ为相对同数据集基线的百分点变化。','',
           '| 数据集 | 设置 | 保留L轴 | 状态 | 最佳轮 | WF1 (%) | ΔWF1 | ACC (%) | ΔACC | 参数量 |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for d in ('iemocap','meld'):
        for row in (r for r in rows if r['dataset']==d):
            tail=(f"{row['epoch']} | {row['weighted_f1']*100:.2f} | {row['delta_wf1_pp']:+.2f} | "
                  f"{row['accuracy']*100:.2f} | {row['delta_acc_pp']:+.2f} | {row['parameter_count']:,}"
                  if row['state']=='completed' else '— | — | — | — | — | —')
            lines.append(f"| {d} | {row['variant']} | {row['temporal_modalities']} | {row['state']} | {tail} |")
    for d in ('iemocap','meld'):
        classes=baselines[d]['config.json']['classes']
        lines+=['',f'## {d} 逐类F1 (%)','', '| 设置 | '+' | '.join(classes)+' |', '|---|'+'---:|'*len(classes)]
        for row in (r for r in rows if r['dataset']==d and r['state']=='completed'):
            lines.append('| '+row['variant']+' | '+' | '.join(f'{v*100:.2f}' for v in row['class_f1'])+' |')
        lines.append('')
    lines+=['指定模态的整个L轴残差更新被绕过，包括当前句自身变换；这不是仅删除历史的纯对照。M轴仍可间接传播该模态的历史信息。QKV、距离衰减和门控仍跨模态共享；结果本身不能证明共享时间参数有问题。本批不添加模态独立衰减参数。失败组保留，不自动重试。']
    (root/'README.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':
    main()
