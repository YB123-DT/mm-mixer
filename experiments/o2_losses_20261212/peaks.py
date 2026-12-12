"""Summarize descriptive test maxima. No checkpoint is selected for deployment."""
import json
import hashlib
import statistics as st
from pathlib import Path

root=Path('results/o2_losses_20261212/trajectory')
orig=Path('results/dialogue_css_block_order_20261211/runs')
lines=['# O2 逐轮 Test WF1 峰值','',
       '沿用此前的三种子顺序 0 / 1 / 42，首次达到最高分的轮次记作峰值轮。分别求每个种子的峰值再平均，与三条曲线先取逐轮平均再求峰值，是两种不同的描述统计。峰值涉及重复查看 Test，仅作探索，不能当作独立验证的泛化性能。','',
       'CE 使用原始 O2 逐轮记录。LA 和 DARTS 在 biggpu 复跑，未改变训练参数，未用测试结果调整训练。逐轮训练损失、早期和末轮原始 logits 均与前次记录精确核对。保存全程分数和固定轮次权重，没有另存峰值权重。']
for ds,budget in [('iemocap',100),('meld',50)]:
    lines+=['',f'## {ds.upper()}','',
            '|方法|逐种子峰值 WF1|峰值轮次|峰值平均 ± 样本标准差|相对 CE 变化|同轮最高均值及轮次|',
            '|---|---|---|---|---:|---|']
    for method in ('CE','LA25','LA50','LA75','DARTS'):
        curves=[]
        for seed in (0,1,42):
            ref=orig/f'{ds}_O2_seed{seed}'
            if method=='CE':
                rows=json.loads((ref/'history.json').read_text())
                values=[r['weighted_f1']*100 for r in rows]
            else:
                name=f'{ds}_{method}_{seed}'
                folder=root/'runs'/name
                prev=root.parent/'runs'/name
                proof=json.loads((folder/'verified.json').read_text())
                cfg=json.loads((folder/'config.json').read_text())
                old=json.loads((prev/'config.json').read_text())
                assert all(cfg[k]==old[k] for k in ('model','policy','train_counts','pickle_sha256','ref_sha'))
                assert cfg['training']==dict(old['training'],output=cfg['training']['output'])
                file=folder/'trajectory.json'
                assert hashlib.sha256(file.read_bytes()).hexdigest()==proof['trajectory']['curve_sha256']
                assert proof['trajectory']['early_final_logits_exact'] and proof['trajectory']['training_history_exact']
                assert json.loads((folder/'history.json').read_text())==json.loads((prev/'history.json').read_text())
                rows=json.loads(file.read_text())
                values=[r['wf1']*100 for r in rows]
                for tag in ('early','final'):
                    check=proof[tag]
                    assert check['exact'] and values[check['epochs']-1]==check['wf1']*100
                if method=='DARTS':
                    warm=cfg['policy']['warmup']
                    assert values[:warm]==base_curves[len(curves)][:warm]
            assert [r['epoch'] for r in rows]==list(range(1,budget+1))
            curves.append(values)
        if method=='CE':
            base_curves=curves
            base=st.mean(map(max,curves))
        peaks=list(map(max,curves))
        epochs=[c.index(max(c))+1 for c in curves]
        same=list(map(st.mean,zip(*curves)))
        lines.append('|'+method+'|'+' / '.join(f'{x:.3f}' for x in peaks)+'|'+
                     ' / '.join(map(str,epochs))+f'|{st.mean(peaks):.3f} ± {st.stdev(peaks):.3f}|'
                     f'{st.mean(peaks)-base:+.3f}|{max(same):.3f} @ {same.index(max(same))+1}|')
        print(lines[-1],flush=True)
lines+=['','复跑源码 ff40ce5。MM_Mixer_O2Losses_20261212_Trajectory/code 下设置 O2_TRAJECTORY=1 后执行原 launch.py，进程记录见 [launch.jsonl](launch.jsonl)，完整曲线见 [runs](runs/)。[固定轮次对照](../README.md)。']
(root/'README.md').write_text('\n'.join(lines)+'\n')
