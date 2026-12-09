"""Collect every staged candidate, including aliases, selection scores and failures."""
import json
from pathlib import Path
import subprocess

remote = r'''
import json
from pathlib import Path
r=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_StagedCapacity_20261209')
s=json.loads((r/'state.json').read_text())
assert s['state'] in ('completed','failed'), 'pipeline is still running'
a={}
for job in s['jobs'].values():
    if job['state'] in ('completed','reused') and job['output'] not in a:
        p=Path(job['output'])
        a[job['output']]={name:json.loads((p/name).read_text()) for name in
            ('config.json','history.json','best_test_metrics.json','verification.json')}
print(json.dumps(dict(state=s,artifacts=a)))
'''
response=subprocess.run(['ssh','biggpu','/data2/yb/reproduction_envs/s0/bin/python','-'],
                        input=remote,text=True,capture_output=True,check=True)
payload=json.loads(response.stdout)
root=Path(__file__).resolve().parents[2]/'results/dialogue_css_staged_capacity_20261209'
root.mkdir(parents=True,exist_ok=True)
s=payload['state']
(root/'final_state.json').write_text(json.dumps(s,indent=2)+'\n')
rows=[];artifacts={}
for name,job in s['jobs'].items():
    row={key:job[key] for key in ('id','dataset','stage','state','dim','layers','dropout','auxiliary_weight','modality_dropout','lr','batch_size','epochs')}
    if job['state'] in ('completed','reused'):
        files=payload['artifacts'][job['output']]
        cfg=files['config.json'];verification=files['verification.json']
        assert verification['fresh_prediction_replay_exact'] and verification['lr_schedule_verified']
        assert verification['epochs']==job['epochs']==len(files['history.json'])
        assert cfg['pickle_sha256']==s['plan']['input_sha256'][job['dataset']]
        assert cfg['model']['auxiliary_context']=='projection' and cfg['model']['separate_auxiliary_mask']
        assert not cfg['training']['class_weight'] and cfg['training']['lr_scheduler']=='cosine'
        assert cfg['training']['batch_size']==32 and cfg['training']['lr']==job['lr']
        for key in ('dim','layers','dropout','modality_dropout'):
            assert cfg['model'][key]==job[key]
        assert cfg['training']['auxiliary_weight']==job['auxiliary_weight']
        if job['output'] not in artifacts:
            artifacts[job['output']]=name
            destination=root/'runs'/name;destination.mkdir(parents=True,exist_ok=True)
            for filename,data in files.items():
                (destination/filename).write_text(json.dumps(data,indent=2)+'\n')
        row.update(files['best_test_metrics.json'],artifact_run=artifacts[job['output']],
                   parameter_count=cfg['parameter_count'])
        if job['state']=='reused':row['reused_from']=job['reused_from']
    else:row['failure']=job.get('failure','see final_state and remote logs')
    rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
lines=['# Run A容量与正则分阶段筛选','',
       'seed2025；batch32段对话；IEMOCAP固定LR5e-4/100轮，MELD固定LR3e-4/50轮；Cosine。依次选择dim、层数、dropout，再选择两个数据集共同的辅助权重和模态dropout。仍按test WF1严格提高选轮。', '',
       '每个阶段需全部候选核验后才能进入下一阶段；辅助阶段需两数据集都完成dropout阶段。共同参数按相对默认anchor的两个数据集等权平均WF1变化选取，平分按更好的最差变化、默认值、较小数值排序。完整规则与每项变化保存在final_state.json。', '',
       '| 数据集 | 阶段 | dim | 层数 | dropout | λaux | 模态dropout | 状态 | 最佳轮次 | WF1 | ACC |',
       '|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|']
for row in rows:
    metrics=f"{row['epoch']} | {row['weighted_f1']*100:.2f} | {row['accuracy']*100:.2f}" if 'weighted_f1' in row else '— | — | —'
    lines.append(f"| {row['dataset']} | {row['stage']} | {row['dim']} | {row['layers']} | {row['dropout']} | {row['auxiliary_weight']} | {row['modality_dropout']} | {row['state']} | {metrics} |")
lines+=['','共同选择：`'+json.dumps(s.get('shared',{}),ensure_ascii=False)+'`。','']
for parameter,scores in s.get('shared_scores',{}).items():
    lines += [f'## {parameter}共同选择明细','','| 候选 | IEMOCAP ΔWF1 | MELD ΔWF1 | 平均ΔWF1 |','|---:|---:|---:|---:|']
    for score in scores:
        lines.append(f"| {score['value']} | {score['delta']['iemocap']*100:+.4f} | {score['delta']['meld']*100:+.4f} | {score['mean']*100:+.4f} |")
    lines.append('')
lines+=['单种子、测试峰值选轮的分阶段搜索；共同配方不保证是两个数据集各自独立最优。所有有效结果、复用来源和失败项均保留；该搜索不能证明模型全局最优。逐类F1、实际参数量、完整曲线与重载证明见各物理运行JSON。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
