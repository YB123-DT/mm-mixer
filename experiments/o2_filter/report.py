"""Validate paired training records and summarize the relation selector."""
from pathlib import Path
from statistics import mean
import json

root=Path('results/o2_filter')
lines=['# O2 的三类关系筛选实验','',
       '固定 Lag36 作为底座。每层每个有效话语槽从同句跨模态 M、时间残差 L、前 1–3 句跨模态 X 中用 Top-p 选择。静态组按模态槽选择，动态组还读取当前层输入。自变换始终保留，L 包括当前时刻并读取经过 M 的历史。筛选针对整个更新分支，未复制 TimeFilter 的 KNN 图、图卷积、噪声路由或均衡损失。','',
       '两组均增加两个 3×256 无偏置矩阵，初始为零。静态输入为固定正交槽编码，动态输入为编码加归一化表征再除以 √2。参数量相同，静态有效自由度更小。Top-p 为 0.70，按累计概率取最小覆盖集合，初始化全开。前向硬筛选，反向用 softmax 直通估计。统计选择次数时包含已选但无可用历史的情况。','',
       '报告单次固定配方的 Test 峰值及固定末轮 WF1。前者有测试集选轮偏差。关闭内容输入保留动态组原编码系数，强制全开保留动态组其余权重。两者均为推理干预。变化率按每层每个模态槽内偏离最常选组合的有效位置数汇总。','']


def read(p):
    return json.loads(p.read_text())


def peak(d):
    return 100*read(d/'best_test_metrics.json')['weighted_f1']


for ds in ['iemocap','meld']:
    lines.extend(['## '+ds.upper(),'','|种子|O2|Lag36|静态|动态|动态−静态|静态末轮|动态末轮|关闭内容|全开|组合变化率 %|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    values=[]
    for seed in [0,1,42]:
        key=f'{ds}_O2_seed{seed}'
        old=Path('results/dialogue_css_block_order_20261211/runs')/key
        lag=Path('results/o2_lag36/runs')/key
        s,d=[root/'runs'/(m+'-'+key) for m in ('static','dynamic')]
        ref=read(old/'config.json')
        ref['training'].pop('output')
        last=[]
        for p in [s,d]:
            c=read(p/'config.json')
            assert c['training'].pop('filter_mode')==p.name.split('-')[0]
            c['training'].pop('output')
            for field in ('training','model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
                assert c[field]==ref[field]
            assert c['parameter_count']==ref['parameter_count']+1572
            h=read(p/'history.json')
            assert len(h)==c['training']['epochs']
            assert [r['learning_rate'] for r in h]==[r['learning_rate'] for r in read(old/'history.json')]
            assert max(r['weighted_f1'] for r in h)*100==peak(p)
            last.append(100*h[-1]['weighted_f1'])
            a=read(p/'diagnosis.json')
            verify=read(p/'verify.json')
            assert verify['reloaded']
            for layer,hist in zip(a['slot_hist'],verify['hist']):
                assert list(map(sum,zip(*layer)))==hist[1:]
        slots=sum(a['slot_hist'],[])
        variation=100*(1-sum(map(max,slots))/sum(map(sum,slots)))
        row=[peak(old),peak(lag),peak(s),peak(d),peak(d)-peak(s),*last,
             100*a['code_only']['wf1'],100*a['all_on']['wf1'],variation]
        values.append(row)
        lines.append(f'|{seed}|'+''.join(f'{v:.3f}|' for v in row))
    lines.extend(['|平均|'+''.join(f'{mean(col):.3f}|' for col in zip(*values)),''])
lines.extend(['## 复核','','biggpu 工作目录 `/data2/yb/multimodalERC/MM_Mixer_O2Filter_20261212`。在独立目录用 s0 Python 运行 prepare.py、check.py，再用 bash launch.sh。训练全部结束后以健康卡 UUID 限制可见设备，分别执行 diagnose.py iemocap 和 diagnose.py meld。每个 diagnosis.json 的 slot_hist 依次按层、T/A/V、M/L/ML/X/MX/LX/MLX 排列。jobs.txt 记录任务和设备。代码在 experiments/o2_filter，原有模型未修改。'])
(root/'README.md').write_text('\n'.join(lines)+'\n')
