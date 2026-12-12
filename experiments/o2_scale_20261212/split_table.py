from pathlib import Path
import json
from statistics import mean

root=Path('results/o2_scale_20261212')
runs=json.loads((root/'split_paths.json').read_text())['runs']
old=json.loads((root/'paths.json').read_text())['runs']
assert len(runs)==len(old)==6
for r,b in zip(runs,old):
    assert r['checkpoint']==b['checkpoint'] and r['results']['ref']==b['results']['ref']
    assert len(r['results'])==25

lines=['# 按时间来源拆分第二次模态交换','',
       '每个位置 j 生成两种替代的第二层消息。以 TVT 为例，第一种只在 j 切断 M₁ 的 T→V，第二种只在 j 以前切断。每次仅把 V 在 M₂ 向 T 发送的消息替换为相应值，保留其他分支。所有 j 同时替换后仍经过 L₂，所以同句指两次 M 发生在同一句，干预效应还可影响后续输出。各干预不可相加。','',
       '六个原始 Test 峰值检查点，三个种子按 0、1、42 排列。表中为替换后减原始 WF1 的百分点变化，正数表示干预后改善。多路径事后探索，不能推出重训收益。','']
for ds in ('iemocap','meld'):
    lines.extend(['## '+ds.upper(),'','|路径|同句三种子|同句平均|历史三种子|历史平均|','|---|---|---:|---|---:|'])
    group=[r['results'] for r in runs if r['ds']==ds]
    for k in old[0]['results']:
        if k=='ref':
            continue
        row=[k]
        for regime in ['current','history']:
            v=[r[regime+'_'+k]['wf1']-r['ref']['wf1'] for r in group]
            row.extend([' / '.join(f'{x:+.3f}' for x in v),f'{mean(v):+.3f}'])
        lines.append('|'+'|'.join(row)+'|')
    lines.append('')
lines+=['biggpu GPU 3，目录 MM_Mixer_O2Path_20261212_Split，任务 1114506。用 s0 环境和 split_paths.json 中的设备 UUID 执行与 replay.py 同目录的 split_paths.py。取回 JSON 后在仓库根运行 experiments/o2_scale_20261212/split_table.py。']
(root/'SPLIT_PATHS.md').write_text('\n'.join(lines)+'\n')
