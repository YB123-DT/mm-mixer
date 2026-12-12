"""Aggregate all paired runs. Run from the repository root."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev

root=Path('results/o2_refine')
seeds=[0,1,42]
modes=['baseline','s4','R1','R2','R3']
rows=[]
def read(p):
    return json.loads(p.read_text())

def avg(mode,metric):
    return mean(r[metric] for r in matched[mode])

lines=['# 四步共享 O2 的迭代分类对照','',
'每组种子 0、1、42。baseline 为独立两层 O2，s4 为共享四步，均复用已有结果。R1 只加多轮监督，R2 只加类别状态，R3 同时使用二者。无原始输入回注。详见[复现说明](../../experiments/o2_refine/README.md)和[逐种子分数](scores.csv)。',
'','固定末轮和末十轮均值作为主要比较。Test 峰值及其样本标准差沿用原有记录方式，选轮存在乐观偏差。所有回放使用该峰值权重。MELD 的训练数据合并 Train 和 Dev。']
for ds in ['iemocap','meld']:
    lines+=['','## '+ds.upper(),'','|模型|参数|峰值 0 / 1 / 42|峰值均值 ± SD|末轮|末十轮|','|---|---:|---|---:|---:|---:|']
    matched={m:[] for m in modes}
    for mode in modes:
        for seed in seeds:
            key=f'{ds}_O2_seed{seed}'
            src=root.parent/'dialogue_css_block_order_20261211/runs'/key
            ref=read(src/'config.json')
            folder=src if mode=='baseline' else (root.parent/'o2_iter' if mode=='s4' else root)/'runs'/(mode+'-'+key)
            cfg=read(folder/'config.json')
            for k in ('pickle_sha256','model','train_dialogue_ids','test_dialogue_ids'):
                assert cfg[k]==ref[k]
            for k,v in ref['training'].items():
                if k not in ('output','axis_mode'):
                    assert cfg['training'][k]==v,k
            h=read(folder/'history.json')
            assert [x['epoch'] for x in h]==list(range(1,ref['training']['epochs']+1))
            scores=[r['weighted_f1']*100 for r in h]
            row=dict(dataset=ds,mode=mode,seed=seed,parameters=cfg['parameter_count'],peak=max(scores),
                     epoch=scores.index(max(scores))+1,final=scores[-1],tail=mean(scores[-10:]))
            if mode.startswith('R'):
                assert read(folder/'verify.json')['reloaded']
                trace=read(folder/'trace.json')
                full=trace['full']
                assert abs(full['wf1'][-1]-max(scores))<1e-6
                for i,x in enumerate(full['wf1'],1):
                    row[f'step{i}']=x
                for k in ('fixes','breaks','n'):
                    row[k]=full[k]
                for k in ('no_feedback','no_carry','neither'):
                    if k in trace:
                        row[k]=trace[k]['wf1'][-1]
                        row[k+'_flips']=trace[k]['flips']
            rows.append(row)
            matched[mode].append(row)
        vals=[r['peak'] for r in matched[mode]]
        byseed=' / '.join(f'{v:.3f}' for v in vals)
        lines.append(f"|{mode}|{row['parameters']:,}|{byseed}|{mean(vals):.3f} ± {stdev(vals):.3f}|{avg(mode,'final'):.3f}|{avg(mode,'tail'):.3f}|")
    lines+=['','同一模型逐步读出。纠正与改错是第一步至第四步的变化，占全部有效话语的比例。','','|模型|第 1 步|第 2 步|第 3 步|第 4 步|纠正 %|改错 %|','|---|---:|---:|---:|---:|---:|---:|']
    for mode in modes[2:]:
        values=[avg(mode,'step'+str(i)) for i in range(1,5)]+[100*avg(mode,k)/avg(mode,'n') for k in ('fixes','breaks')]
        lines.append('|'+mode+'|'+'|'.join(f'{x:.3f}' for x in values)+'|')
    lines+=['','冻结权重关闭路径后，报告 WF1 与完整模型的差值，括号内为平均预测翻转条数。负差值表示关掉后变差。这项干预没有重新训练。','','|模型|关闭概率反馈|关闭分数累积|两者关闭|','|---|---:|---:|---:|']
    for mode in ('R2','R3'):
        lines.append('|'+mode+'|'+'|'.join(f"{avg(mode,k)-avg(mode,'peak'):+.3f} ({avg(mode,k+'_flips'):.1f})" for k in ('no_feedback','no_carry','neither'))+'|')
with (root/'scores.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[-1]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
(root/'README.md').write_text('\n'.join(lines)+'\n')
