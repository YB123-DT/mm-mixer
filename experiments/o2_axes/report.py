"""Run from repo root. Validate new runs against each originally saved O2 recipe."""
from pathlib import Path
import csv
import json
from statistics import mean, stdev

out=Path('results/o2_axes')


def read(p):
    return json.loads(p.read_text())


def wf(row):
    return 100*row['weighted_f1']


labels={'baseline':'O2','12_ZZH':'QK 用 Z，V 用 H','joint':'按头联合混合','rank':'FFN 秩 128','share':'跨层共享'}
plans=read(out/'plan.json')
counts=read(out/'checks.json')
lines=['# O2 四方向配对重训','',
       '两套数据各三个种子。O2 来自同种子的既有记录。固定末轮及末十轮为主要对照，另列沿用原协议的 Test 峰值。峰值有选轮偏差。MELD 合并 Train 和 Dev。诊断选型只读训练集指标，但诊断权重本身按 Test 峰值选择，不能视为独立验证。','',
       '- QKV 两层都让 Q、K 读取 M 后表示，V 读取本层 M 前表示。门控和残差使用 M 后的表示。',
       '- 联合混合在原 O2 上按层、同异说话人关系、注意力头分别学习 3×3 有符号矩阵，在时序注意力聚合前混合 Value。矩阵初始化为单位阵。保留原始 M。缺失的源 V 置零，历史键仍需目标槽存在。',
       '- 低秩将两层 FFN 的每个线性权重按随机初始矩阵的截断 SVD 分成两个秩 128 因子，保留偏置和原激活。这里只测试通道低秩，不等于完整 Tucker 分解。',
       '- 跨层共享把一个完整 MLD 块执行两次，减少独立参数，前向次数保持不变。','',
       '[冻结诊断](DIAGNOSTICS.md) · [逐种子汇总](scores.csv) · [启动记录](jobs.txt)','']
records=[]
for ds in ('iemocap','meld'):
    lines.extend(['## '+ds.upper(),'','|设置|参数|末轮|末十轮|末十轮差值|峰值 0 / 1 / 42|峰值均值 ± 样本标准差|峰值差值|',
                 '|---|---:|---:|---:|---:|---|---:|---:|'])
    for mode in ['baseline',*plans]:
        group=[]
        for seed in (0,1,42):
            key=f'{ds}_O2_seed{seed}'
            old=Path('results/dialogue_css_block_order_20261211/runs')/key
            p=old if mode=='baseline' else out/'runs'/(mode+'-'+key)
            cfg=read(p/'config.json')
            orig=read(old/'config.json')
            if mode!='baseline':
                assert cfg['training'].pop('axis_mode')==mode
                v=read(p/'verify.json')
                assert v['reloaded'] and v['mode']==mode and v['parameters']==cfg['parameter_count']
                assert read(p/'status.json')['state']=='complete'
            for c in (cfg,orig):
                c['training'].pop('output')
            for field in ['model','training','train_dialogue_ids','test_dialogue_ids','pickle_sha256']:
                assert cfg[field]==orig[field]
            assert cfg['parameter_count']==counts[f'{mode}_{ds}']
            h=read(p/'history.json')
            assert len(h)==cfg['training']['epochs']
            assert [(x['epoch'],x['learning_rate']) for x in h]==[(x['epoch'],x['learning_rate']) for x in read(old/'history.json')]
            peak=max(h,key=wf)
            assert peak['epoch']==read(p/'best_test_metrics.json')['epoch']
            group.append(dict(dataset=ds,mode=mode,seed=seed,parameters=cfg['parameter_count'],
                              final=wf(h[-1]),last10=mean(map(wf,h[-10:])),peak=wf(peak),epoch=peak['epoch'],
                              peak_acc=100*peak['accuracy'],peak_macro=100*peak['macro_f1']))
        if mode=='baseline':
            baseline=group
        for a,b in zip(group,baseline):
            for k in ('final','last10','peak'):
                a['delta_'+k]=a[k]-b[k]
        records.extend(group)
        def avg(k):
            return mean(r[k] for r in group)
        peaks=[r['peak'] for r in group]
        scores=' / '.join(f'{v:.3f}' for v in peaks)
        lines.append(f"|{labels[mode]}|{group[0]['parameters']:,}|{avg('final'):.3f}|{avg('last10'):.3f}|{avg('delta_last10'):+.3f}|{scores}|{mean(peaks):.3f} ± {stdev(peaks):.3f}|{avg('delta_peak'):+.3f}|")
    lines.append('')
with (out/'scores.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
    w.writeheader()
    w.writerows(records)
lines+=['## 复核','','服务器 biggpu，目录 MM_Mixer_O2Axes_20261212，使用 s0 环境。诊断 GPU 2，任务 1151932。训练队列 1157813，健康 GPU 2、3。以独立目录运行 experiments/o2_axes 中的脚本，按 diag.py、screen.py、prepare.py、check.py、launch.py 顺序执行。诊断限制 CUDA_VISIBLE_DEVICES 为 diag.json 内的 UUID。原 O2 快照路径见 replay.py，服务器保存权重。结果复制到 results/o2_axes 后，从仓库根运行 tables.py 和 report.py。']
(out/'README.md').write_text('\n'.join(lines)+'\n')
