"""Run from repository root after syncing compact artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev,median

root=Path('results/o2_iter')
modes=['baseline','s1','s2','s3','s4','r2','r3','r4']
seeds=[0,1,42]
scores=[]
lines=['# O2 共享迭代实验','',
'两个数据集各三个种子（0、1、42）。baseline 为独立两层 O2，sK 重用同一个 M→L→D 块 K 次，rK 从第二次起在块前混入 10% 的投影初值，保留 90% 的上一轮输出。初值使用同一份 dropout 和缺失掩码。单步无回注。训练只监督最终输出。各深度分别训练，s2 和 baseline 沿用原实验。','',
'固定末轮和末十轮平均为主要比较。Test 峰值按历史口径列出，存在选轮偏差。MELD 合并 Train 和 Dev。以下推理诊断使用这些峰值权重，仅用于探索。推理耗时是 V100 上整套测试集已驻留 GPU 的前向时间，batch 32，预热 3 次，计时 15 次取中位数，两次复测在卡 0 和 2 上各跑三个种子，表中取六个计时中位数的中位数。不含数据读取和特征提取。','',
'[逐种子记录](scores.csv) · [可复现步骤](../../experiments/o2_iter/README.md)']
def read(p):
    return json.loads(p.read_text())
for ds in ('iemocap','meld'):
    lines+=['','## '+ds.upper(),'','|模式|参数|末轮|末十轮|峰值 0 / 1 / 42|峰值均值 ± 样本标准差|全测试集 ms|','|---|---:|---:|---:|---|---:|---:|']
    traces={}
    for mode in modes:
        traces[mode]=[]
        timings=[]
        for seed in seeds:
            key=f'{ds}_O2_seed{seed}'
            folder=(root.parent/'dialogue_css_block_order_20261211/runs'/key if mode=='baseline'
                    else root.parent/'o2_axes/runs'/('share-'+key) if mode=='s2'
                    else root/'runs'/(mode+'-'+key))
            cfg=read(folder/'config.json')
            if mode!='baseline':
                assert read(folder/'verify.json')['reloaded']
            values=[r['weighted_f1']*100 for r in read(folder/'history.json')]
            assert len(values)==(100 if ds=='iemocap' else 50)
            trace=read(root/f'trace/{mode}_{ds}_{seed}.json')
            traces[mode].append(trace)
            repeat=read(root/f'timing2/trace/{mode}_{ds}_{seed}.json')
            assert abs(trace['trajectory'][-1]['wf1']-repeat['trajectory'][-1]['wf1'])<1e-6
            timings.extend([trace['ms'],repeat['ms']])
            assert abs(max(values)-trace['trajectory'][trace['steps']-1]['wf1'])<1e-6
            scores.append(dict(dataset=ds,mode=mode,seed=seed,parameters=cfg['parameter_count'],steps=trace['steps'],
                               final=values[-1],tail=mean(values[-10:]),peak=max(values),epoch=values.index(max(values))+1,ms=trace['ms']))
        a=scores[-3:]
        def avg(k):
            return mean(x[k] for x in a)
        peaks=[x['peak'] for x in a]
        byseed=' / '.join(f'{x:.3f}' for x in peaks)
        lines.append(f"|{mode}|{avg('parameters'):,}|{avg('final'):.3f}|{avg('tail'):.3f}|{byseed}|{avg('peak'):.3f} ± {stdev(peaks):.3f}|{median(timings):.2f}|")
    lines+=['','### 固定权重逐步读出','','s2 的第三、四步是推理外推。s4、r4 训练四步。所有步骤使用同一分类头。每步各项取有效话语均值，再平均三个种子。变化量为相邻拼接表示之差的 L2 范数，纠正和改错均以全部有效话语为分母。','','|模式|步|WF1|表示范数|变化量|翻转 %|纠正 %|改错 %|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode in ('s2','s4','r4'):
        for j in range(4):
            vals=[mean(t['trajectory'][j][k] for t in traces[mode]) if j or k in ('wf1','norm') else None
                  for k in ('wf1','norm','change','flip','fixed','broken')]
            lines.append(f'|{mode}|{j+1}|'+ '|'.join('—' if v is None else f'{v:.2f}' for v in vals)+'|')
    lines+=['','若前两步类别相同则取第二步，否则取第四步。该规则仅读出已有预测，未跳过上下文计算。不能据此推断实际加速。','','|模式|四步预测不变 %|首错末对 %|首对末错 %|两步退出 %|模拟退出 WF1|','|---|---:|---:|---:|---:|---:|']
    for mode in ('s2','s4','r4'):
        lines.append(f'|{mode}|'+ '|'.join(f'{mean(t[k] for t in traces[mode]):.2f}' for k in ('stable','late_win','late_loss','exit2','exit_wf1'))+'|')
with (root/'scores.csv').open('w') as fp:
    writer=csv.DictWriter(fp,fieldnames=list(scores[0]),lineterminator=chr(10))
    writer.writeheader()
    writer.writerows(scores)
(root/'README.md').write_text('\n'.join(lines)+'\n')
