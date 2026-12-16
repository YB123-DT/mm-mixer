"""Run inside biggpu M3ED_ref_1216 after all reference runs finish."""
import json
from pathlib import Path
import numpy as np

report = {}
for model in ['magtkd','confilmer']:
    runs=[]
    for seed in [0,1,42]:
        root=Path('fast' if model=='confilmer' and seed else '.')
        folder=root/f'{model}_{seed}'
        config=json.loads((folder/'config.json').read_text())
        assert config['sha256']=='74bd6668cb8135fd8b0efc32d461d85f57b08f69a837a01b92a74260d5efee2e'
        vals=[float(l.split()[3]) for l in folder.with_suffix('.log').read_text().splitlines()
              if l.startswith(f'{model} {seed} ')]
        assert len(vals)==config['epochs']
        r=json.loads((folder/'metrics.json').read_text())
        assert r['seed']==seed and r['epoch']==int(np.argmax(vals))+1 and r['val_wf1']==max(vals)
        assert len(r['class_f1'])==7
        assert abs(np.average(r['class_f1'],weights=[358,1855,734,218,736,65,235])-r['wf1'])<1e-6
        runs.append(dict(**r,config=config,history=vals))
    report[model]=dict(runs=runs)
print(json.dumps(report,indent=2))
