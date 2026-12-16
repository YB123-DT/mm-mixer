"""Compare fixed internal teachers on held-out shows and official validation. No fitting."""
import sys
import json
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path.cwd().parent/'O2_ThreeViews_20261215'))
from three import RAW,mask_net
from experiments.o2_m3ed import run
from simplex import views

torch.set_num_threads(1)
info={}
previous=None
for ds in ('f4','f1'):
    path=Path('show_'+ds+'_tav')
    split=json.loads((path/'split.json').read_text())
    data=run.load(RAW,RAW/json.loads((path/'config.json').read_text())['pickle'])
    data['hold']={k:data['train'][k] for k in split['calibration']}
    if previous:
        for subset in ('train','val'):
            for k,rows in data[subset].items():
                assert all(torch.equal(rows[i],previous[subset][k][i]) for i in (0,2,3,4))
    previous=data
    info[ds]={}
    for v in views:
        d=Path(f'show_{ds}_{v}')
        if not (d/'verified.json').exists():
            continue
        model=run.O2('m3ed_is10' if ds=='f1' else 'm3ed')
        if v!='tav':
            mask_net(model,v)
        model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True))
        out={}
        for subset in ('hold','val'):
            rows=data[subset]
            out[subset]=run.score(model,rows,'cpu')['wf1']
            if subset=='hold':
                p=torch.cat(list(run.cache([model],rows,'cpu').values()),1)[0]
                y=torch.cat([r[-1] for r in rows.values()])
                np.testing.assert_allclose(p[torch.arange(len(y)),y],np.load(d/'private.npz')['p'])
        print(ds,v,out,flush=True)
        info[ds][v]=out
if all(len(x)==4 for x in info.values()):
    Path('audit.json').write_text(json.dumps(info,indent=2)+'\n')
