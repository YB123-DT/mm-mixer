"""Run from repo root with prior scale cache as first argument."""
from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import runpy
import numpy as np

root=Path('results/o2_scale_20261212')
with redirect_stdout(io.StringIO()):
    matched=runpy.run_path(str(Path(__file__).with_name('pairs.py')))['details']
runs=json.loads((root/'edges.json').read_text())['runs']
assert [r['seed'] for r in runs]==[0,1,42]
boot=np.random.default_rng(20261212).multinomial(31,np.ones(31)/31,size=5000)
results={}
union_counts=np.zeros(4,dtype=int)
refs=[np.array([r["prediction"] for r in json.loads(Path(f"results/dialogue_synib_negative_followup_20261211/confidence/iemocap_{m}_seed0.json").read_text())["rows"]]) for m in "TA"]
for run in runs:
    seed=run['seed']
    ref=Path(f'results/dialogue_css_block_order_20261211/runs/iemocap_O2_seed{seed}')
    assert json.loads((ref/'verification.json').read_text())['checkpoint_sha256']==run['checkpoint']
    ref=json.loads((ref/'best_test_predictions.json').read_text())
    y,p=map(np.asarray,(ref['labels'],ref['predictions']))
    ids=np.repeat(np.arange(31),run['lengths'])
    assert len(y)==len(ids)==1623
    e=np.concatenate([r['e'] for r in matched if r['ds']=='iemocap' and r['seed']==seed])
    assert (p[e]!=y[e]).all()
    def scores(pred):
        cm=np.bincount(ids*36+y*6+pred,minlength=31*36).reshape(31,36)
        m=np.vstack([cm.sum(0),boot@cm]).reshape(-1,6,6)
        support=m.sum(2)
        f1=2*m.diagonal(axis1=1,axis2=2)/np.maximum(support+m.sum(1),1)
        return 100*(f1*support).sum(1)/support.sum(1)
    base=scores(p)
    saved=np.zeros(len(y),dtype=bool)
    for edge,item in run['cuts'].items():
        q=p.copy()
        i,j=np.array(item['changes']).T
        q[i]=j
        score=scores(q)
        saved |= q==y
        assert abs(score[0]-100*item['wf1'])<1e-8
        results.setdefault(edge,[]).append((score[0],score-base,((p!=y)&(q==y)).sum(),
            ((p==y)&(q!=y)).sum(),(q[e]==y[e]).sum()))
    any_right=(refs[0][e]==y[e])|(refs[1][e]==y[e])
    union_counts += [any_right.sum(),saved[e][any_right].sum(),(~any_right).sum(),saved[e][~any_right].sum()]
a,b,c,d=union_counts
assert (a,c)==(494,438)
lines=['# IEMOCAP O2 六条有向边干预','',
       '按源 → 目标，在两层同时把 W[目标,源] 置零，覆盖整段对话。其他边、自连接、残差、缺失掩码和分类头保持原状。每次从原权重出发。固定 Test 峰值选轮的三个检查点，未训练。基线 WF1 为 72.057 / 71.765 / 71.688。','',
       '种子顺序为 0 / 1 / 42。Δ 为删边减基线，单位为百分点。纠正与误伤按三个种子的测试记录合计，重复话语不视作独立样本。末列为前次 932 条匹配错误中改判正确的数量。','',
       '|关闭边|WF1|Δ|平均 Δ|95% 区间|纠正|误伤|匹配错例纠正|',
       '|---|---|---|---:|---|---:|---:|---:|']
for edge,rows in results.items():
    scores,deltas,*counts=zip(*rows)
    d=np.mean(deltas,axis=0)
    lo,hi=np.percentile(d[1:],[2.5,97.5])
    lines.append('|'+edge.replace('->','→')+'|'+' / '.join(f'{s:.3f}' for s in scores)+'|'+
                 ' / '.join(f'{x[0]:+.3f}' for x in deltas)+f'|{d[0]:+.3f}|[{lo:+.3f}, {hi:+.3f}]|'+
                 '|'.join(str(sum(x)) for x in counts)+'|')
lines+=['','配对区间基于 31 段对话的 5000 次 bootstrap，各种子共享重采样索引，重新计算 WF1 后平均差值。未做多重比较校正，未覆盖训练随机性。边的端点是槽位，第二层已含混合信息。该干预测量固定模型的依赖程度，无法推断删边重新训练的效果。',
        '', '在 biggpu 的 MM_Mixer_O2Scale_20261212/edges 内用原 replay.py 同目录的 edges.py 运行，沿用原解释器及 GPU 3 UUID。已验证每次两层实际路由只有指定边被清零，恢复后 logits 精确相同。[逐句预测变化及权重](edges.json) 使用原 Test 顺序的零基索引。复算时从仓库根目录运行 python experiments/o2_scale_20261212/edge_report.py CACHE，CACHE 为原六份 O2 缓存目录。']
a,b,c,d=union_counts
lines += ["", f"对匹配错例按记录取六次纠正的并集。独立 T 或 A 至少一个正确的 {a} 条中有 {b} 条（{b/a:.1%}）至少一种删边可纠正。独立 T 和 A 都错的 {c} 条中有 {d} 条（{d/c:.1%}）。逐条事后选边需要真标签，仅作诊断。"]
(root/'EDGES.md').write_text('\n'.join(lines)+'\n')
