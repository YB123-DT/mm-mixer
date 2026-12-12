"""Run from the repository root after retrieval."""
import json
from pathlib import Path
from statistics import mean, stdev, median

root=Path('results/o2_source12')
lines=['# O2 跨层来源路径对照','',
       '对第一层每条非对角边，在整段对话里关闭该边，计算第二层 Value 与原始 Value 之差（原始减关闭）。第一层 L、D 按槽独立，因此分两次前向即可覆盖六条边。按中间槽和最终目标，在 M₂ 原始更新上叠加该差值乘可学习的有符号系数，随后共用原始 dropout。每个来源有回流和转发两种目的，共 12 个系数。初始为零，两个附加前向复用原始 dropout 随机状态，差值停止梯度。主路径正常反传。来源差值含同句和历史，非线性下不能解释为可加的独立信息份额。','',
       'O2 使用已有同配方训练记录。两组各取 Test 峰值，有选轮偏差。另报告固定末段。推理干预均使用新增模型同一检查点，原有 M、L、D 始终保留。合并来源为对相同中间槽和目标槽的两个系数取平均。分数为 WF1 百分数，标准差使用样本标准差。','']


def read(p):
    return json.loads(p.read_text())


def score(r):
    return r['weighted_f1']*100


for ds in ('iemocap','meld'):
    rows=[]
    secondary=[]
    lines.extend(['## '+ds.upper(),'','|种子|O2|来源修正|变化|去回流修正|去转发修正|合并来源|全部修正关闭|峰值轮|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for seed in (0,1,42):
        key=f'{ds}_O2_seed{seed}'
        p=root/'runs'/key
        old=Path('results/dialogue_css_block_order_20261211/runs')/key
        a,b=[read(d/'config.json') for d in (old,p)]
        b['training'].pop('path_mode')
        for cfg in (a,b):
            cfg['training'].pop('output')
        for k in ['model','training','train_dialogue_ids','test_dialogue_ids','pickle_sha256']:
            assert a[k]==b[k]
        assert b['parameter_count']==a['parameter_count']+12
        verify=read(p/'verify.json')
        assert verify['reloaded']
        histories=[read(d/'history.json') for d in (old,p)]
        assert len(histories[0])==len(histories[1])==a['training']['epochs']
        assert [r['learning_rate'] for r in histories[0]]==[r['learning_rate'] for r in histories[1]]
        peaks=[max(h,key=score) for h in histories]
        assert score(peaks[1])==score(read(p/'best_test_metrics.json'))
        ref,on=map(score,peaks)
        off=read(p/'ablation.json')
        modes=['no_return','no_relay','tied_sources','off']
        row=[ref,on,on-ref,*[score(off[k]) for k in modes]]
        rows.append(row)
        secondary.append([mean(map(score,h[-10:])) for h in histories]+[score(h[-1]) for h in histories]+
                         [100*r[k] for k in ['accuracy','macro_f1'] for r in peaks])
        lines.append(f'|{seed}|'+''.join(f'{v:.4f}|' for v in row)+str(peaks[1]['epoch'])+'|')
        print(ds,seed,'flips',[off[k]['flips'] for k in modes],'max coeff',max(abs(v) for w in verify['weights'] for pair in w for v in pair))
        if seed==0:
            t=off['benchmark']
    lines.append('|平均|'+''.join(f'{mean(v):.4f}|' for v in zip(*rows))+'—|')
    lines.extend(['','|指标|O2|来源修正|','|---|---:|---:|'])
    stats=list(map(mean,zip(*secondary)))
    for i,name in enumerate(['末十轮 WF1','末轮 WF1','峰值轮 ACC','峰值轮 Macro-F1','峰值 WF1 标准差']):
        r=stats[2*i:2*i+2] if i<4 else [stdev(v) for v in list(zip(*rows))[:2]]
        lines.append(f'|{name}|{r[0]:.4f}|{r[1]:.4f}|')
    lines+=['',f"参数量 {a['parameter_count']:,} → {b['parameter_count']:,}。seed 0 首个测试批次 {t['shape']}，有效话语 {t['valid']}。同一个模型关闭和开启额外路径的前向中位耗时为 {median(t['times_ms']['off']):.2f} 和 {median(t['times_ms']['on']):.2f} ms/批，倍率 {t['ratio']:.2f}。",'']
lines+=['计时在 biggpu 的 GPU 2 上，输入已在 GPU，预热后交替测量，每种模式 4 组、每组 20 次前向，组前后同步。单批计时受共享设备负载影响。','',
        '目录 MM_Mixer_O2Source12_20261212。用 s0 环境在独立目录运行 prepare.py、check.py、bash launch.sh，再用 ablate.py 分别传 iemocap 和 meld。检查和评测限制 CUDA_VISIBLE_DEVICES 为健康卡 UUID。提交内容含配置、每轮历史、重载证明、任务清单和消融结果。服务器保留权重。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
