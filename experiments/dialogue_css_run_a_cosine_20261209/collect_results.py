"""Collect every terminal cosine run, preserving failures and full LR histories."""
import json
from pathlib import Path
import subprocess

remote = r'''
import json
from pathlib import Path
r=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_RunA_Cosine_20261209')
s=json.loads((r/'state.json').read_text())
assert s['state'] in ('completed','failed')
assert len(s['jobs'])==12 and all(j['state'] in ('completed','failed') for j in s['jobs'].values())
a={}
for name,j in s['jobs'].items():
    if j['state']=='completed':
        a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in
                 ('config.json','history.json','best_test_metrics.json','verification.json')}
print(json.dumps(dict(state=s,artifacts=a)))
'''
response=subprocess.run(['ssh','biggpu','/data2/yb/reproduction_envs/s0/bin/python','-'],
                        input=remote,text=True,capture_output=True,check=True)
payload=json.loads(response.stdout)
repo=Path(__file__).resolve().parents[2]
root=repo/'results/dialogue_css_run_a_cosine_20261209'
root.mkdir(parents=True,exist_ok=True)
(root/'final_state.json').write_text(json.dumps(payload['state'],indent=2)+'\n')
rows=[]
for name,job in payload['state']['jobs'].items():
    row={k:job[k] for k in ('id','dataset','state','dim','lr','epochs','batch_size')}
    if job['state']=='completed':
        files=payload['artifacts'][name]
        cfg=files['config.json'];check=files['verification.json']
        assert check['fresh_prediction_replay_exact'] and check['lr_schedule_verified']
        assert check['epochs']==job['epochs'] and cfg['source_commit']==payload['state']['source_commit']
        assert cfg['model']['auxiliary_context']=='projection' and cfg['model']['separate_auxiliary_mask']
        assert not cfg['training']['class_weight'] and cfg['training']['lr_scheduler']=='cosine'
        assert cfg['model']['dropout']==.5 and cfg['training']['batch_size']==32
        base=json.loads((repo/'results/dialogue_css_controlled_20261209'/f"{job['dataset']}_A"/'config.json').read_text())
        for key in ('pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert cfg[key]==base[key]
        for key,value in base['model'].items():
            if key not in ('dim','dropout'):
                assert cfg['model'][key]==value
        for key,value in base['training'].items():
            if key not in ('output','dim','dropout','lr','batch_size','lr_scheduler'):
                assert cfg['training'][key]==value
        dest=root/name;dest.mkdir(exist_ok=True)
        for filename,value in files.items():
            (dest/filename).write_text(json.dumps(value,indent=2)+'\n')
        row.update(files['best_test_metrics.json'],parameter_count=cfg['parameter_count'])
    else:
        row['failure']=job.get('failure','see remote logs')
    rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
lines=['# Run A Cosine学习率筛选','',
       '全部batch为32段对话，layers2、dropout0.5、seed2025，保持Run A主干、辅助权重0.3、模态dropout0.1及无类别权重CE。IEMOCAP预算100轮，MELD预算50轮。Cosine每轮训练与评测后更新，T_max为预算，eta_min为0。仍按test WF1严格提高选轮。','',
       '| 数据集 | dim | 初始LR | 状态 | 最佳轮次 | WF1 (%) | ACC (%) |',
       '|---|---:|---:|---|---:|---:|---:|']
for row in rows:
    tail=f"{row['epoch']} | {row['weighted_f1']*100:.2f} | {row['accuracy']*100:.2f}" if row['state']=='completed' else '— | — | —'
    lines.append(f"| {row['dataset']} | {row['dim']} | {row['lr']:.0e} | {row['state']} | {tail} |")
lines+=['','这是单种子学习率筛选。原始Run A使用dropout0.4且没有Cosine；因此与原版比较时，不能把变化单独归因于学习率。所有结果及失败项均保留；目标71.5/66.3只是实验期望。完整LR轨迹、配置、逐类F1、参数量和调度器/重载核验见各组JSON。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
