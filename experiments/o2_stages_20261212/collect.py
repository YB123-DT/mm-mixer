"""Verify stage-controls against the per-seed O2 configs and generate the paired report."""
import json
from pathlib import Path
from statistics import mean, stdev
from sklearn.metrics import f1_score

root = Path('results/o2_stages_20261212')
original = Path('results/dialogue_css_block_order_20261211/runs')
seeds = (0,1,42)
source = 'efd078801c4ae0c2dec64addfe2d67f024180d60'


def read(path):
    return json.loads(path.read_text())


def check(path, ref, stage):
    cfg = read(path/'config.json')
    if stage != 'S0':
        assert cfg['source_commit']==source
        assert cfg['model']==dict(ref['model'],m_stage=stage)
        assert cfg['training']==dict(ref['training'],m_stage=stage,output=cfg['training']['output'])
        for k in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256','selection','class_weights'):
            assert cfg[k]==ref[k]
    assert cfg['parameter_count']==2608258-(66057 if stage in ('S1','S3') else 0)
    v=read(path/'verification.json')
    assert v['fresh_prediction_replay_exact'] and v['lr_schedule_verified'] and v['epochs']==100
    scores=read(path/'best_test_metrics.json')
    assert scores==v['selected']
    hist=read(path/'history.json')
    assert len(hist)==100 and max(hist,key=lambda x:x['weighted_f1'])['epoch']==scores['epoch']
    pred=read(path/'best_test_predictions.json')
    assert len(pred['labels'])==1623
    assert abs(f1_score(pred['labels'],pred['predictions'],average='weighted')-scores['weighted_f1'])<1e-10
    return scores


lines=['# IEMOCAP 两层 O2 的分阶段 M 轴重训','',
       '复用同种子 S0。S1 移除第二层 M，S2 仅在第二层屏蔽 T↔V 两条直接边，S3 移除第一层 M。L、D 和最终拼接线性分类头均保留。S1、S3 各 2,542,201 参数。S0、S2 各 2,608,258 参数，S2 中两个系数不参与前向。保留参数初始化一致，删除 M 后 dropout 随机数序列会变化。','',
       '固定原 CSS 特征，32 段对话一批，256 维，8 头，dropout 0.5，模态 dropout 0.1，学习率 0.0005，Cosine 100 轮，无权重 CE。沿用 Test 峰值 WF1 选轮，结果用于探索。每个新运行均完成 100 轮并独立重载复核。','',
       '|结构|WF1 0 / 1 / 42|均值 ± 样本标准差|相对 S0 逐种子变化|平均变化|ACC|Macro F1|选轮|',
       '|---|---|---|---|---:|---:|---:|---|']
baselines=[]
classes=[]
for stage in ('S0','S1','S2','S3'):
    results=[]
    for seed in seeds:
        ref=original/f'iemocap_O2_seed{seed}'
        path=ref if stage=='S0' else root/'runs'/f'{stage}_{seed}'
        results.append(check(path,read(ref/'config.json'),stage))
    scores=[100*r['weighted_f1'] for r in results]
    if stage=='S0':
        baselines=scores
    delta=[a-b for a,b in zip(scores,baselines)]
    lines.append('|'+stage+'|'+' / '.join(f'{s:.3f}' for s in scores)+
                 f'|{mean(scores):.3f} ± {stdev(scores):.3f}|'+' / '.join(f'{s:+.3f}' for s in delta)+
                 f'|{mean(delta):+.3f}|'+''.join(f'{100*mean(r[k] for r in results):.3f}|' for k in ('accuracy','macro_f1'))+
                 ' / '.join(str(r['epoch']) for r in results)+'|')
    classes.append('|'+stage+'|'+'|'.join(f'{100*mean(v):.2f}' for v in zip(*(r['class_f1'] for r in results)))+'|')
lines+=['','三种子逐类 F1 均值','','|结构|Happy|Sad|Neutral|Angry|Excited|Frustrated|','|---|---:|---:|---:|---:|---:|---:|',*classes,'',
        '训练源码 '+source+'，biggpu 的 /data2/yb/multimodalERC/MM_Mixer_O2Stages_20261212。tmux 会话 mm_o2stages。每个运行的日志为同名 .log，命令、PID、设备 UUID 见 [launch.jsonl](launch.jsonl)。从冻结 code 目录执行 experiments/o2_stages_20261212/launch.py。首次入口错误未产生训练记录，修正后重新启动全部任务。权重仅保留在服务器。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
