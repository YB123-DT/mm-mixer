"""Run at repository root after copying the six result directories."""
import json
from pathlib import Path
from statistics import mean, stdev

out = Path('results/o2_lag36')
base = Path('results/dialogue_css_block_order_20261211/runs')


def read(path):
    return json.loads(path.read_text())


def score(row):
    return row['weighted_f1']*100


lines=['# O2 与新增 36 个时滞系数的对照','',
       '两个 M 层分别复用各自的 Value 投影，对前 1、2、3 句各学习六条非对角有向边。参数从零开始。源位置缺失时输入为零，当前目标槽缺失时屏蔽输出。只运行一次预定配置，沿用 O2 的 CSS 输入、训练预算与无权重 CE。基线使用已有 O2 记录。','',
       'Test 峰值用于和先前探索结果对照，有测试集选轮偏差。末轮固定为 100 / 50。关闭时滞列使用同一个新增模型的峰值权重，仅在推理时清零时滞项。均值行的标准差按三个种子计算，使用样本标准差。','']
for ds in ('iemocap','meld'):
    lines += ['## '+ds.upper(),'','|种子|O2 峰值|+36 峰值|峰值变化|+36 峰值轮次|O2 末轮|+36 末轮|关闭时滞|','|---|---:|---:|---:|---:|---:|---:|---:|']
    values=[]
    for seed in [0,1,42]:
        key=f'{ds}_O2_seed{seed}'
        old, new=base/key,out/'runs'/key
        b,c=[read(p/'config.json') for p in (old,new)]
        for field in ['model','train_dialogue_ids','test_dialogue_ids','pickle_sha256']:
            assert b[field]==c[field]
        for cfg in (b,c):
            cfg['training'].pop('output')
        assert b['training']==c['training']
        assert c['parameter_count']==b['parameter_count']+36 and read(new/'verify.json')['reloaded']
        a,h=[read(p/'history.json') for p in (old,new)]
        assert len(a)==len(h)==c['training']['epochs']
        assert [r['learning_rate'] for r in h]==[r['learning_rate'] for r in a]
        peak=max(h,key=score)
        assert peak['epoch']==read(new/'best_test_metrics.json')['epoch']
        orig=score(max(a,key=score))
        row=[orig,score(peak),score(peak)-orig,peak['epoch'],score(a[-1]),score(h[-1]),score(read(new/'lag_off.json'))]
        values.append(row)
        lines.append(f'|{seed}|'+''.join(f'{v:.3f}|' if i!=3 else f'{v}|' for i,v in enumerate(row)))
    lines.append('|平均|'+''.join(f'{mean(v):.3f} ± {stdev(v):.3f}|' if i!=3 else '—|' for i,v in enumerate(zip(*values))))
    lines+=['',f"参数量 {b['parameter_count']:,} → {c['parameter_count']:,}。学习率 {c['training']['lr']}，dropout {c['training']['dropout']}，每批 32 段对话。",'']
lines+=['## 复核','','biggpu 工作目录为 `/data2/yb/multimodalERC/MM_Mixer_O2Lag36_20261212`。在独立目录用 s0 环境依次执行 prepare.py、run.py check_iemocap_O2_seed0 check_meld_O2_seed0、bash launch.sh。核验后分别对两个数据集运行 ablate.py。训练参数直接读取冻结 O2 配置。jobs.txt 保存任务与设备，runs 下保留配置、逐轮历史、重载校验、推理干预与分类指标。权重留在服务器。']
(out/'README.md').write_text('\n'.join(lines)+'\n')
