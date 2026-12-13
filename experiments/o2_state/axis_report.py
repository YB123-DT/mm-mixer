"""Validate all axis experiments and compute paired outcomes without exporting utterances."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from report import HERE, ROOT, read, summarize, write

root = Path(sys.argv[1])
out = ROOT / 'o2_state_axes'
out.mkdir(exist_ok=True)
assert (root/'controller.log').read_text().strip() == 'complete'
for line in (root/'manifest.txt').read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
scores, forecasts, audit = [], [], {}
for ds in ('iemocap','meld'):
    for seed in (0,1,42):
        key=f'{ds}_O2_seed{seed}'
        for variant in ('W2','W3'):
            run=root/'runs'/variant/key
            cfg=read(run/'config.json')
            state=read(run/'status.json')
            assert state['state']=='complete'
            assert cfg['training']['state_axis']==variant
            log=(root/'logs'/f'check_{variant}_{ds}_{seed}').read_text().strip()
            assert log.endswith(f"{variant}/{key} {state['best']['epoch']} verified")
            result, prior = summarize(root,ds,seed,variant)
            for row in result:
                if row['mode']=='O2':
                    if variant=='W3':
                        continue
                    row.update(variant='O2',mode='full',changes=0)
                scores.append(row)
            forecasts.extend(prior)
            record={k:cfg[k] for k in ('environment','source_commit','training','parameter_count','pickle_sha256')}
            record['hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run.glob('*.json'))}
            audit[f'{variant}/{key}']=record
write(out/'scores.csv',scores)
write(out/'forecast.csv',forecasts)
summary=[]
for ds in ('iemocap','meld'):
    for variant in ('O2','W2','W3'):
        for mode in ('full','no_events','no_state'):
            rows=[r for r in scores if (r['dataset'],r['variant'],r['mode'])==(ds,variant,mode)]
            if not rows:
                continue
            assert len(rows)==3
            summary.append(dict(dataset=ds,variant=variant,mode=mode,
                                **{k:mean(r[k] for r in rows) if rows[0][k]!='' else ''
                                   for k in ('params','wf1','acc','shift_acc','stay_acc','first_acc','her','last10','changes')}))
write(out/'summary.csv',summary)
(out/'audit.json').write_text(json.dumps(dict(jobs=(root/'jobs.txt').read_text().splitlines(),
    manifest=(root/'manifest.txt').read_text().splitlines(),runs=audit),indent=2)+'\n')
