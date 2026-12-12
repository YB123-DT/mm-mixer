"""Reconstruct both single-layer interventions from sparse prediction changes."""
from pathlib import Path
import json
import hashlib
import numpy as np
from sklearn.metrics import f1_score

root = Path('results/o2_scale_20261212')
other, ta, joint = [json.loads((root/f).read_text()) for f in
                    ('other_layers.json','ta_layers.json','edges.json')]
assert other['source']==ta['source']==joint['source']
assert other['script']==hashlib.sha256(Path(__file__).with_name('edges.py').read_bytes()).hexdigest()
rows = {}
for run,prev,both in zip(other['runs'],ta['runs'],joint['runs']):
    assert all(run[k]==prev[k]==both[k] for k in ('checkpoint','seed','wf1','data','config','lengths'))
    ref=Path('results/dialogue_css_block_order_20261211/runs')/f"iemocap_O2_seed{run['seed']}"
    assert json.loads((ref/'verification.json').read_text())['checkpoint_sha256']==run['checkpoint']
    saved=json.loads((ref/'best_test_predictions.json').read_text())
    y,p=map(np.array,(saved['labels'],saved['predictions']))
    assert len(y)==1623 and abs(f1_score(y,p,average='weighted')-run['wf1'])<1e-10
    cuts={**run['cuts'],**prev['cuts']}
    assert len(cuts)==12
    for edge,baseline in both['cuts'].items():
        for block in (1,2):
            item=cuts[f'{edge}_B{block}']
            assert item['weights']==baseline['weights']
            q=p.copy()
            for i,j in item['changes']:
                assert q[i]==p[i] and j!=p[i]
                q[i]=j
            f=f1_score(y,q,average='weighted')
            assert abs(f-item['wf1'])<1e-10
            rows.setdefault((edge,block),[]).append([100*f,100*(f-run['wf1']),
                ((p!=y)&(q==y)).sum(),((p==y)&(q!=y)).sum()])
assert [r['seed'] for r in other['runs']]==[0,1,42]
assert len(rows)==12
lines=['# IEMOCAP O2 单层单边干预','',
       '原始 WF1 为 72.057 / 71.765 / 71.688。按源→目标清零指定层 W[目标,源]，整段对话生效。每次恢复原参数，未训练。Δ 为干预减基线，单位为百分点。纠正和误伤按种子级记录累计。','',
       '|边|层|WF1 0 / 1 / 42|Δ 0 / 1 / 42|平均 Δ|仅 1、42 平均 Δ|纠正|误伤|',
       '|---|---|---|---|---:|---:|---:|---:|']
for (edge,block),records in rows.items():
    score,d,fix,harm=np.array(records).T
    lines.append('|'+edge.replace('->','→')+f'|{block}|'+
        ' / '.join(f'{s:.3f}' for s in score)+'|'+' / '.join(f'{s:+.3f}' for s in d)+
        f'|{d.mean():+.3f}|{d[1:].mean():+.3f}|{int(fix.sum())}|{int(harm.sum())}|')
for b in (1,2):
    arr=np.array([v for (edge,block),v in rows.items() if block==b])[:,:,1]
    print(b,arr.mean(),arr[:,1:].mean(),arr[1:].mean(),arr[1:,1:].mean())
lines+=['','[T→A 原记录](ta_layers.json) 与[其余五条边](other_layers.json) 共 36 次，复用同一批 Test 峰值检查点。第二层的源槽已含跨模态信息。单边效应无法相加推断整层移除效果。','',
        'biggpu 的 MM_Mixer_O2Scale_20261212/other_layers 使用原解释器和 GPU 3，命令为 python edges.py --split-other。对照原始路由逐项检查、核对恢复后 logits，仓库根目录运行 python experiments/o2_scale_20261212/layer_report.py 可复算。']
(root/'LAYER_EDGES.md').write_text('\n'.join(lines)+'\n')
