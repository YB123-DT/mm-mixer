"""Compare paired seed records, with fixed windows independent of checkpoint selection."""
import json
from pathlib import Path
from statistics import mean, stdev

out=Path('results/o2_softlag')
lines=['# 保留 O2 的 M、L 更新，仅软门控时滞项','',
       '每层以当前目标槽的 Pre-LN 向量计算三个倍率 2σ(Wx)，对应前 1、2、3 句。W 为跨槽共享的 3×256 矩阵，每层独立。初始倍率为 1，36 个有向时滞系数从零开始，故初始输出等价于 O2。门控允许放大和抑制，无硬筛选。总计比 O2 多 1572 个参数。','',
       'O2、Lag36、硬筛选沿用同配方存档。按各自 Test 峰值比较有选轮偏差。另列固定末轮及末十轮平均 WF1。倍率固定为 1 和时滞清零均为同一软门控峰值检查点的推理干预，不能代表重训效果。单位为百分数，差值按未四舍五入的结果计算。','']


def read(p):
    return json.loads(p.read_text())


def wf(row):
    return row['weighted_f1']*100


for ds in ['iemocap','meld']:
    rows=[]
    windows=[]
    secondary=[]
    for seed in (0,1,42):
        key=f'{ds}_O2_seed{seed}'
        paths=[Path('results/dialogue_css_block_order_20261211/runs')/key,
               Path('results/o2_lag36/runs')/key,
               Path('results/o2_filter/runs')/('dynamic-'+key),out/'runs'/key]
        cfgs=[read(p/'config.json') for p in paths]
        histories=[read(p/'history.json') for p in paths]
        for cfg,h,p in zip(cfgs,histories,paths):
            for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
                assert cfg[k]==cfgs[0][k]
            args=cfg['training']
            for k in ('output','filter_mode','gate_mode'):
                args.pop(k,None)
            assert args==cfgs[0]['training'] and len(h)==args['epochs']
            assert [(r['epoch'],r['learning_rate']) for r in h]==[(r['epoch'],r['learning_rate']) for r in histories[0]]
            assert max(map(wf,h))==wf(read(p/'best_test_metrics.json'))
        assert cfgs[-1]['parameter_count']==cfgs[0]['parameter_count']+1572==cfgs[2]['parameter_count']
        assert read(paths[-1]/'verify.json')['reloaded']
        peaks=[max(h,key=wf) for h in histories]
        scores=list(map(wf,peaks))
        off=read(paths[-1]/'ablation.json')
        rows.append([*scores,scores[-1]-scores[0],scores[-1]-scores[1],wf(off['lag_gate']),wf(off['lag'])])
        windows.append([mean(map(wf,h[-10:])) for h in histories]+[wf(h[-1]) for h in histories])
        secondary.append([100*r[k] for k in ('accuracy','macro_f1') for r in peaks])
        print(ds,seed,peaks[-1]['epoch'],off['lag_gate']['flips'],off['lag']['flips'])
    lines.extend(['## '+ds.upper(),'','|种子|O2|Lag36|动态硬筛选|软门控|相对 O2|相对 Lag36|固定倍率 1|时滞清零|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for tag,row in zip([0,1,42,'均值'],rows+[list(map(mean,zip(*rows)))]):
        lines.append(f'|{tag}|'+''.join(f'{x:.3f}|' for x in row))
    lines+=['','|指标|O2|Lag36|动态硬筛选|软门控|','|---|---:|---:|---:|---:|']
    for tag,vs in [('峰值 WF1 样本标准差',list(map(stdev,zip(*rows)))[:4]),
                   ('末十轮 WF1',list(map(mean,zip(*windows)))[:4]),('末轮 WF1',list(map(mean,zip(*windows)))[4:]),
                   ('峰值轮 ACC',list(map(mean,zip(*secondary)))[:4]),('峰值轮 Macro-F1',list(map(mean,zip(*secondary)))[4:])]:
        lines.append(f'|{tag}|'+''.join(f'{x:.3f}|' for x in vs))
    lines.append('')
lines+=['## 复核','','biggpu 目录 `/data2/yb/multimodalERC/MM_Mixer_O2SoftLag_20261212`，jobs.txt 记录任务与设备。独立目录运行 experiments/o2_softlag 的 prepare.py、run.py check_iemocap_O2_seed0 check_meld_O2_seed0、bash launch.sh。训练结束后以健康 GPU 的 UUID 限制可见设备，分别对两个数据集执行 ablate.py。使用 s0 Python 环境。原始数据和权重保留在服务器。']
(out/'README.md').write_text('\n'.join(lines)+'\n')
