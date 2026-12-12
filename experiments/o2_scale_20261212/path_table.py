from pathlib import Path
import json
from statistics import mean

root=Path('results/o2_scale_20261212')
runs=json.loads((root/'paths.json').read_text())['runs']
assert len(runs)==6
lines=['# O2 有向路径干预','','固定六个 Test 峰值检查点。以 TAT 为例，在整个对话中先暂时关闭第一层 T→A，缓存经 L₁、D₁ 得到的第二层 A 的 Value。恢复第一层，仅将第二层 A→T 使用的 Value 换成缓存值。保留其他第二层输入、掩码和路由。TAV 则把同一个替代值只用于 A→V。包含同句和跨句影响，回到同类槽不等于同一节点。','',
       '表中为替换后减原始 WF1，单位为百分点。正值表示削弱该路径后分数提高。固定权重的探索性结果，无法预测重训收益。路径间有重叠，变化不可加。','','|路径|IEMOCAP 0 / 1 / 42|均值|MELD 0 / 1 / 42|均值|','|---|---|---:|---|---:|']
for k in runs[0]['results']:
    if k=='ref':
        continue
    row=[k]
    for ds in ('iemocap','meld'):
        group=[r['results'] for r in runs if r['ds']==ds]
        v=[r[k]['wf1']-r['ref']['wf1'] for r in group]
        row+=[' / '.join(f'{x:+.3f}' for x in v),f'{mean(v):+.3f}']
    lines.append('|'+'|'.join(row)+'|')
lines+=['','biggpu GPU 2，工作目录 MM_Mixer_O2Path_20261212，任务 1106261。在 s0 环境用 paths.json 内的 UUID 限定设备，运行与 replay.py 同目录的 path_probe.py。输出复制至本目录，在仓库根运行 experiments/o2_scale_20261212/path_table.py。']
(root/'PATHS.md').write_text('\n'.join(lines)+'\n')
