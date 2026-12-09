"""Collect all six completed controls without downloading model checkpoints."""
import json
from pathlib import Path
import subprocess

REMOTE = r"""
import json
from pathlib import Path
r = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_Controlled_20261209')
s = json.loads((r/'state.json').read_text())
assert s['state'] == 'completed'
artifacts = {}
for name, job in s['jobs'].items():
    assert job['state'] == 'completed'
    files = {f: json.loads((r/'runs'/name/f).read_text()) for f in
             ('config.json','history.json','best_test_metrics.json','verification.json')}
    assert files['verification.json']['fresh_prediction_replay_exact']
    assert len(files['history.json']) == job['epochs']
    artifacts[name] = files
weighted = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_IEMOCAP_V2_20261209/runs/b32_lr3e-04')
reference = {f: json.loads((weighted/f).read_text()) for f in
             ('config.json','best_test_metrics.json','verification.json')}
print(json.dumps(dict(state=s, artifacts=artifacts, weighted_iemocap_reference=reference)))
"""
response = subprocess.run(['ssh','biggpu','/data2/yb/reproduction_envs/s0/bin/python','-'],
                          input=REMOTE, text=True, capture_output=True, check=True)
payload = json.loads(response.stdout)
root = Path(__file__).resolve().parents[2]/'results/dialogue_css_controlled_20261209'
root.mkdir(parents=True, exist_ok=True)
(root/'final_state.json').write_text(json.dumps(payload['state'],indent=2)+'\n')
rows = []
for name, files in payload['artifacts'].items():
    dest = root/name
    dest.mkdir(exist_ok=True)
    for filename, data in files.items():
        (dest/filename).write_text(json.dumps(data,indent=2)+'\n')
    cfg, metrics = files['config.json'], files['best_test_metrics.json']
    assert not cfg['training']['class_weight'] and cfg['class_weights'] is None
    assert cfg['source_commit'] == payload['state']['source_commit']
    rows.append(dict(run=name, dataset=cfg['model']['dataset'],
                     **{k:metrics[k] for k in ('epoch','weighted_f1','accuracy','macro_f1','class_f1')}))
by_name = {row['run']:row for row in rows}
for dataset in ('iemocap','meld'):
    base = payload['artifacts'][dataset+'_baseline']['config.json']
    for variant in ('A','B'):
        cfg = payload['artifacts'][dataset+'_'+variant]['config.json']
        for k in ('pickle_sha256','train_dialogue_ids','test_dialogue_ids','train_class_counts'):
            assert cfg[k] == base[k]
        excluded = {'separate_auxiliary_mask','auxiliary_context'}
        assert {k:v for k,v in cfg['model'].items() if k not in excluded} == {k:v for k,v in base['model'].items() if k not in excluded}
        excluded = {'output','separate_auxiliary_mask','auxiliary_context'}
        assert {k:v for k,v in cfg['training'].items() if k not in excluded} == {k:v for k,v in base['training'].items() if k not in excluded}
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
ref = payload['weighted_iemocap_reference']
weighted_cfg = ref['config.json']
current_cfg = payload['artifacts']['iemocap_B']['config.json']
assert ref['verification.json']['state'] == 'verified'
assert weighted_cfg['training']['class_weight'] and weighted_cfg['class_weights'] is not None
for k, v in weighted_cfg['model'].items():
    assert current_cfg['model'][k] == v
for k in ('pickle_sha256','train_dialogue_ids','test_dialogue_ids','train_class_counts'):
    assert current_cfg[k] == weighted_cfg[k]
for k, v in weighted_cfg['training'].items():
    if k not in {'output','class_weight'}:
        assert current_cfg['training'][k] == v
(root/'weighted_iemocap_reference.json').write_text(json.dumps(ref,indent=2)+'\n')
lines = ['# 单变量辅助分支实验', '',
         'biggpu；seed 2025；六组均完成规定轮数并通过精确重载核验。IEMOCAP：batch32、LR3e-4、100轮；MELD：batch8、LR1e-4、50轮。全部无权重CE，辅助系数0.3，按test WF1严格提高选轮。', '',
         '| 数据集 | 版本 | 最佳轮次 | WF1 (%) | ACC (%) |',
         '|---|---|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['dataset']} | {row['run'].split('_')[-1]} | {row['epoch']} | {row['weighted_f1']*100:.2f} | {row['accuracy']*100:.2f} |")
lines += ['', 'baseline：首版辅助mask及投影辅助头；A：只拆physical/dropped辅助mask；B：A基础上把辅助头放到首层单模态L之后。三组参数结构相同，路由均保留对角线。', '']
for dataset in ('iemocap','meld'):
    baseline, a, b = (by_name[dataset+'_'+variant] for variant in ('baseline','A','B'))
    lines.append(f"- {dataset}：A−baseline = {(a['weighted_f1']-baseline['weighted_f1'])*100:+.4f} WF1百分点；B−A = {(b['weighted_f1']-a['weighted_f1'])*100:+.4f}；B−baseline = {(b['weighted_f1']-baseline['weighted_f1'])*100:+.4f}。")
weighted = ref['best_test_metrics.json']['weighted_f1']
unweighted = by_name['iemocap_B']['weighted_f1']
lines += ['', f'IEMOCAP同为batch32/LR3e-4、physical辅助mask及首层L辅助头时，此前加权版WF1为{weighted*100:.2f}，当前无权重B为{unweighted*100:.2f}，相差{(unweighted-weighted)*100:+.4f}个百分点。参考配置和重载核验见weighted_iemocap_reference.json。', '',
          'MELD此前加权网格没有batch8组，不能把两批最高分之差完全归因于类别权重。本次也没有改变路由对角线，因为原版和修改版均未屏蔽它。ACC和WF1的相对大小不是Bug判据。', '',
          '这是单种子、按测试集峰值选择的诊断结果，不能据此宣称稳定提升或泛化改善。没有追加其他参数搜索。', '',
          '每组保留最终配置、完整训练曲线、逐类F1、最佳轮次和重载核验；服务器保留checkpoint及完整预测。源码版本见final_state.json。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
