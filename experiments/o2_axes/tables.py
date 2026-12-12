"""Generate human-readable diagnostic tables from the archived JSON."""
import csv
import json
import hashlib
from pathlib import Path
from statistics import mean
import numpy as np
from screen import screen

root=Path('results/o2_axes')
audit=json.loads((root/'diag.json').read_text())
for k,p in [('script','diag.py'),('rules','rules.json')]:
    assert audit[k]==hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
runs=audit['runs']
assert screen(runs)==json.loads((root/'plan.json').read_text())
def save(name,cols,items):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols.split())
        w.writerows(items)


def delta(r,split,k):
    vals=r[split]['scores']
    return vals[k]-vals['O2']


save('interventions','dataset seed split mode WF1 delta_pp',
     ([r['ds'],r['seed'],split,k,v,delta(r,split,k)] for r in runs for split in ('train','test')
      for k,v in r[split]['scores'].items()))
save('attention','dataset seed split layer relation pair head rows cosine first_dist second_dist',
     ([r['ds'],r['seed'],split,1+i//2,('intra','inter')[i%2],pair,j+1,*v]
      for r in runs for split in ('train','test') for i,layer in enumerate(r[split]['att'])
      for pair,heads in zip(['TA','TV','AV'],layer) for j,v in enumerate(heads)))
save('spectrum','dataset seed stage e8 e16 e32 e64 e128 r90 r95 r99 eff effT effA effV',
     ([r['ds'],r['seed'],k,*[s[j] for j in 'e8 e16 e32 e64 e128 r90 r95 r99 erank'.split()],*s['per_slot']]
      for r in runs for k,s in r['spectra'].items()))
save('similarity','dataset seed cka_train cka_test Q K V FFN M',
     ([r['ds'],r['seed'],r['train']['cka'],r['test']['cka'],*[r['params'][j] for j in ['Q','K','V','ffn','M']]] for r in runs))
lines=['# O2 四项冻结诊断','',
       '原六个 Test 峰值检查点按存档重放。候选判定只使用训练划分，规则见 experiments/o2_axes/rules.json。历史选轮已使用 Test，不能视作独立验证。数值按三个种子等权平均。','',
       'H 为本块 M 前，Z 为 M 后。替换 Q/K/V 的输入，保持残差、时间门控输入和其余计算。第二层 H 已含第一层融合。层号 12 表示两层。rank k 为中心化训练集 PCA 的前 k 个方向，按可用话语槽展开成 (L×M) 行、256 列，在单个位置投影并恢复缺失掩码。shared 直接用第一层替换第二层。','']
for ds in ('iemocap','meld'):
    g=[r for r in runs if r['ds']==ds]
    lines+=['## '+ds.upper(),'','### 干预前后 WF1 变化（百分点）','','|替换|训练|测试第一层|测试第二层|测试两层|','|---|---:|---:|---:|---:|']
    def diff(k,split='test'):
        return mean(delta(r,split,k) for r in g)
    for key in g[0]['train']['scores']:
        if key.startswith('12_'):
            code=key[3:]
            lines.append(f'|{code}|{diff(key,"train"):+.3f}|'+''.join(f'{diff(loc+"_"+code):+.3f}|' for loc in ['1','2','12']))
    lines+=['','训练列为两层同时替换。','','### 特征谱及测试集单位置截断','','|位置|有效秩|95% 秩|秩8|秩16|秩32|秩64|秩128|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for stage in g[0]['spectra']:
        v=[mean(r['spectra'][stage][k] for r in g) for k in ('erank','r95')]
        lines.append(f'|{stage}|{v[0]:.1f}|{v[1]:.1f}|'+''.join(f'{diff(stage+"_"+str(k)):+.3f}|' for k in [8,16,32,64,128]))
    lines+=['','有效秩为归一化协方差特征值熵的指数。激活低秩不能保证 FFN 权重也低秩。','','### 注意力余弦（测试集）','','|层与关系|T-A|T-V|A-V|','|---|---:|---:|---:|']
    for kind,v in zip(['L1 同','L1 异','L2 同','L2 异'],np.array([r['test']['att'] for r in g])[...,1].mean((0,3))):
        lines.append('|'+kind+'|'+''.join(f'{x:.3f}|' for x in v))
    lines+=['','对每对模态取共同可用的查询和键，至少两个有效候选。同说话人含当前句。各头等权，距离单位为话语位置。','','### 共享','',
            f"第一与第二块输出按有效槽展开，测试线性 CKA {mean(r['test']['cka'] for r in g):.3f}，直接复用第一层的测试变化 {diff('shared'):+.3f} 个百分点。",'']
lines+=['[全部干预](interventions.csv) · [逐头注意力与距离](attention.csv) · [谱及分槽有效秩](spectrum.csv) · [层间参数余弦和 CKA](similarity.csv)']
(root/'DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n')
