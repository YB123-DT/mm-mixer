"""Verify complete matched runs and emit compact paired comparisons."""
import csv
import statistics as st
from pathlib import Path

directory = Path('results/o2_kd_rank_sensitivity')
lines = ['|输入|方案|0|1|42|WF1 均值 ± 样本标准差|ACC|Macro F1|',
         '|---|---|---:|---:|---:|---:|---:|---:|']
contrasts = []
for ds in ['iemocap','meld','f1','f4']:
    with (directory/f'{ds}_scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==12 and len({r['checkpoint'] for r in rows})==12
    scores = {}
    for mode in ['R0','R1','R2','R3']:
        group = [r for r in rows if r['mode']==mode]
        assert [int(r['seed']) for r in group]==[0,1,42]
        assert len({r['target_hash'] for r in group})==1
        wf = [float(r['wf1']) for r in group]
        scores[mode] = wf
        values = [ds,mode,*(f'{x:.2f}' for x in wf),f'{st.mean(wf):.2f} ± {st.stdev(wf):.2f}']
        values += [f'{st.mean(float(r[k]) for r in group):.2f}' for k in ('accuracy','macro')]
        lines.append('|'+'|'.join(values)+'|')
    for left,right in [('R1','R0'),('R2','R0'),('R3','R1')]:
        diff = [x-y for x,y in zip(scores[left],scores[right])]
        contrasts.append(f'|{ds}|{left} − {right}|'+'|'.join(f'{v:+.2f}' for v in [*diff,st.mean(diff)])+'|')
lines += ['', '|输入|WF1 差值|0|1|42|均值|','|---|---|---:|---:|---:|---:|',*contrasts]
print('\n'.join(lines))
