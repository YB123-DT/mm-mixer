from pathlib import Path
import numpy as np,json
root=Path('../../..')
x=np.load(root/'.o2_view_quality/iemocap.npz')
d={l.split()[0]:l.split(']:',1)[1].strip() for p in (root/'IEMOCAP_extract/IEMOCAP_full_release/Session5/dialog/transcriptions').glob('*.txt') for l in p.read_text(errors='replace').splitlines() if ']:' in l}
turns=[[k[-4],d[k]] for k in x['ids']]
for ds in ('iemocap','f4'):
    if ds=='f4':
        x=np.load(root/'mm_cross1221/f4_cdcp_42.npz')
        turns=x['ids'].tolist()
    (root/f'mm_qwen1222/{ds}.json').write_text(json.dumps([turns,x['lengths'].tolist(),x['y'].tolist()]))
