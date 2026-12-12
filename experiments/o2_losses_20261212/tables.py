"""Write a compact paired report after report.py verifies all runs."""
import csv
import statistics as st
from pathlib import Path

root=Path('results/o2_losses_20261212')
lines=['# O2 训练期 LA 与 DARTS 对照','',
       '两个数据集各运行 5 个配置 × 3 个种子，全部从头训练。早期和末轮检查点均在启动前固定，重载后逐项核对 logits。未用本轮 Test 得分选轮。此前 O2 设置和早期观察窗口参考过历史 Test 曲线，结果用于探索。MELD 合并 Train 与 Dev。','',
       'LA25、LA50、LA75 的 τ 分别为 0.25、0.50、0.75。DARTS 正确和错误距离阈值为 0.7、0.3，按 O2 短训练周期将 CE 预热缩短为 5、2 轮。评估全部话语，统一用原始 softmax。ECE 为 15 个等宽置信区间的加权绝对校准误差。高置信错指最大概率 ≥ 0.75 且预测错误，占全测试样本的百分比。Δ 为相对同轮 CE 的百分点差。','']
for ds in ['iemocap','meld']:
    rows=list(csv.DictReader((root/(ds+'.csv')).open()))
    assert len(rows)==30
    lines+=[f'## {ds.upper()}','',f'[逐种子指标、类别 F1、LoMa 和 Neutral 预测率]({ds}.csv)','']
    for tag in ['early','final']:
        data=[r for r in rows if r['tag']==tag]
        lines+=[f"### 第 {data[0]['epoch']} 轮",'',
                '|方法|WF1 0 / 1 / 42|均值 ± 样本标准差|逐种子 Δ|均值 Δ|ACC|Macro-F1|ECE ↓|高置信错 ↓|',
                '|---|---|---|---|---:|---:|---:|---:|---:|']
        subsets={}
        for name in ('CE','LA25','LA50','LA75','DARTS'):
            g=[r for r in data if r['method']==name]
            assert [int(r['seed']) for r in g]==[0,1,42]
            subsets[name]=g
            v=[float(r['WF1']) for r in g]
            delta=[a-float(b['WF1']) for a,b in zip(v,subsets['CE'])]
            cells=[name,' / '.join(f'{s:.2f}' for s in v),f'{st.mean(v):.2f} ± {st.stdev(v):.2f}',
                   ' / '.join(f'{s:+.2f}' for s in delta),f'{st.mean(delta):+.2f}']
            cells.extend(f'{st.mean(float(r[k]) for r in g):.2f}' for k in ('ACC','MacroF1','ECE','HC_wrong'))
            lines.append('|'+'|'.join(cells)+'|')
        cols=[k for k in data[0] if k.startswith('F1_')]
        lines+=['','|类别 F1|'+'|'.join(k[3:] for k in cols)+'|','|---|'+'---:|'*len(cols)]
        for name,g in subsets.items():
            lines.append('|'+name+'|'+'|'.join(f'{st.mean(float(r[k]) for r in g):.2f}' for k in cols)+'|')
        lines.append('')
lines+=['[配置与复现说明](../../experiments/o2_losses_20261212/README.md) · [启动记录](launch.jsonl) · [重载核验和训练记录](runs/)']
(root/'README.md').write_text('\n'.join(lines)+'\n')
