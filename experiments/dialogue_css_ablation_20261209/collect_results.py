"""Collect eight verified Run A ablations and their existing reference scores."""
import json
from pathlib import Path
import subprocess

FLAGS = {'no_l': 'temporal_axis', 'no_speaker': 'speaker_decoupling',
         'static_m': 'dynamic_modality', 'no_aux_entropy': 'auxiliary_entropy'}
REMOTE = r"""
import json
import sys
from pathlib import Path
r = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_Ablation_20261209')
s = json.loads((r/'state.json').read_text())
assert s['state'] == 'completed' and len(s['jobs']) == 8
artifacts = {}
for name, job in s['jobs'].items():
    assert job['state'] == 'completed'
    files = {f: json.loads((r/'runs'/name/f).read_text()) for f in
             ('config.json','history.json','best_test_metrics.json','verification.json')}
    assert files['verification.json']['fresh_prediction_replay_exact']
    assert len(files['history.json']) == job['epochs']
    artifacts[name] = files
sys.path.insert(0, str(r/'code'))
from dialogue_mixer import DialogueMMMixer, MixerConfig
baseline_counts = {}
for dataset in ('iemocap','meld'):
    cfg_path = r.parent/'MM_Mixer_DialogueCSS_Controlled_20261209'/'runs'/f'{dataset}_A'/'config.json'
    cfg = json.loads(cfg_path.read_text())
    model = DialogueMMMixer(MixerConfig(**cfg['model']))
    baseline_counts[dataset] = sum(p.numel() for p in model.parameters())
print(json.dumps(dict(state=s, artifacts=artifacts, baseline_parameter_counts=baseline_counts)))
"""


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def parameter_count(config):
    return config.get('parameter_count', config.get('trainable_parameters',
                      config.get('parameter_counts')))


response = subprocess.run(['ssh','biggpu','/data2/yb/reproduction_envs/s0/bin/python','-'],
                          input=REMOTE, text=True, capture_output=True, check=True)
payload = json.loads(response.stdout)
repo = Path(__file__).resolve().parents[2]
root = repo/'results/dialogue_css_ablation_20261209'
write_json(root/'final_state.json', payload['state'])
baselines, rows = {}, []
for dataset in ('iemocap','meld'):
    source = repo/'results/dialogue_css_controlled_20261209'/f'{dataset}_A'
    baseline = {f: json.loads((source/f).read_text()) for f in
                ('config.json','best_test_metrics.json','verification.json')}
    assert baseline['verification.json']['state'] == 'verified'
    assert baseline['verification.json']['fresh_prediction_replay_exact']
    baseline['config.json']['parameter_count'] = payload['baseline_parameter_counts'][dataset]
    baseline['config.json']['parameter_count_provenance'] = 'Equivalent full architecture reconstructed from frozen ablation source; original baseline config did not record parameter count.'
    baselines[dataset] = baseline
    for filename, data in baseline.items():
        write_json(root/'baselines'/f'{dataset}_A'/filename, data)
    metric = baseline['best_test_metrics.json']
    rows.append(dict(run=f'{dataset}_Run_A', dataset=dataset, variant='Run_A',
                     baseline=True, delta_wf1_pp=0., delta_acc_pp=0.,
                     parameter_count=parameter_count(baseline['config.json']), **metric))

for name, files in payload['artifacts'].items():
    cfg, metric = files['config.json'], files['best_test_metrics.json']
    job = payload['state']['jobs'][name]
    dataset, flag = job['dataset'], FLAGS[job['variant']]
    base, base_metric = baselines[dataset]['config.json'], baselines[dataset]['best_test_metrics.json']
    assert not cfg['training']['class_weight'] and cfg['class_weights'] is None
    assert cfg['source_commit'] == payload['state']['source_commit']
    for key in ('pickle_sha256','train_dialogue_ids','test_dialogue_ids','train_class_counts'):
        assert cfg[key] == base[key]
    for key in FLAGS.values():
        assert cfg['model'][key] == (key != flag)
        assert cfg['training'][key] == (key != flag)
        assert base['model'].get(key, True)
    for key, value in base['model'].items():
        if key not in FLAGS.values():
            assert cfg['model'][key] == value
    for key, value in base['training'].items():
        if key not in {'output', *FLAGS.values()}:
            assert cfg['training'][key] == value
    for filename, data in files.items():
        write_json(root/name/filename, data)
    rows.append(dict(run=name, dataset=dataset, variant=job['variant'], baseline=False,
                     delta_wf1_pp=100*(metric['weighted_f1']-base_metric['weighted_f1']),
                     delta_acc_pp=100*(metric['accuracy']-base_metric['accuracy']),
                     parameter_count=parameter_count(cfg), **metric))

write_json(root/'summary.json', rows)
lines = ['# Run A四项独立消融', '',
         '全部8组从头独立训练，seed 2025。IEMOCAP：batch32、LR3e-4、100轮；MELD：batch8、LR1e-4、50轮。全部无类别权重CE、physical辅助mask、投影辅助头、因果历史；辅助系数0.3。按test WF1严格提高选轮。', '',
         '基线复用已完成且精确重载核验通过的Run A；本批8组也均完成全轮数和精确重载核验。除对应的一项开关外，数据哈希、划分与训练配置均核对一致。', '',
         '| 数据集 | 版本 | 最佳轮次 | WF1 (%) | ΔWF1 (百分点) | ACC (%) | ΔACC (百分点) | 参数量 |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
for dataset in ('iemocap','meld'):
    for row in (r for r in rows if r['dataset'] == dataset):
        params = row['parameter_count'] if row['parameter_count'] is not None else '未记录'
        lines.append(f"| {dataset} | {row['variant']} | {row['epoch']} | {row['weighted_f1']*100:.2f} | {row['delta_wf1_pp']:+.2f} | {row['accuracy']*100:.2f} | {row['delta_acc_pp']:+.2f} | {params} |")
lines += ['', '- `no_l`：所有block的下游L轴均移除，输入的预提取特征保持不变。',
          '- `no_speaker`：用普通单路因果对话注意力替代intra/inter解耦，保留正相对距离衰减，去掉说话人融合门。',
          '- `static_m`：每层使用跨样本共享的无bias Linear(3,3)带符号权重，保留LN、D维value投影、残差和dropout；不做softmax归一化，缺失源和目标仍显式mask。',
          '- `no_aux_entropy`：同时移除辅助头/辅助损失，以及动态路由和最终聚合的熵输入，保留可用性mask。该项是用户指定的联合消融。', '',
          '静态M替换同时减少参数量；本项比较的是两种具体模块，不能单独区分样本动态性与容量差异。基线参数量由冻结代码中的等价完整结构重建，原始训练配置没有记录该数值；重建来源记在基线配置中。', '',
          '每项收益均是待检验假设，不保证消融必降。这是单种子、按test峰值选轮的诊断，不能据此声称稳定提升或泛化效果。未追加超参数搜索；失败日志由队列保留，不会自动重试或选择性隐藏。', '',
          '逐类F1见summary.json和各组best_test_metrics.json；完整配置、训练曲线及核验记录随结果保存。checkpoint和完整预测留在服务器，未上传权重。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
