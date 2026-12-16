"""Run from a private sibling of O2_ThreeViews_20261215 on biggpu."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

out = Path.cwd()
base = out.parent
jobs = base/'O2_ThreeViews_20261215'
sys.path.insert(0, str(jobs))
from three import mask_net
from human import m3_annotations

ds = sys.argv[1]
m3 = ds in ('f1','f4')
torch.set_num_threads(1)
archive = base/('O2_M3ED_20261213' if m3 else 'O2_KDHigh_20261213')/ds
if m3:
    from experiments.o2_m3ed import run
    raw = Path('/data2/yb/datasets/M3ED/official')
    cfg = json.loads((archive/'config.json').read_text())
    rows = run.load(raw,raw/cfg['pickle'])['val']
    ann = m3_annotations(raw,'val')
    keys = list(rows)
    y = torch.cat([r[-1] for r in rows.values()])
    votes = np.array([r for k in keys for r in ann[k]])
    assert np.array_equal(votes[:,0],y.numpy()) and len(y)==2821
    meta = dict(votes=votes[:,2:],lengths=[len(r[-1]) for r in rows.values()])
else:
    os.chdir(archive)
    sys.path[:0]=[str(archive/'code'),str(archive)]
    import kd
    cfg = kd.setup(ds,42)
    keys = cfg['test_dialogue_ids']
    assert set(keys).isdisjoint(cfg['train_dialogue_ids'])
    rawdata=pickle.loads(Path(cfg['training']['pickle']).read_bytes(),encoding='latin1')
    meta=dict(ids=[str(u) for k in keys for u in rawdata[0][k]],lengths=[len(rawdata[0][k]) for k in keys])
    ref=np.load(base/'O2_Redundancy_20261215'/f'{ds}_42_test.npz')
    y=torch.tensor(ref['y'])
    assert np.array_equal(meta['lengths'],ref['lengths'])

with torch.inference_mode():
    for view in ('tav','tv','av','ta'):
        d=jobs/f'{ds}_{view}_teacher'
        if view=='tav':
            d=archive/('ce_42' if m3 else f'base/{ds}_O2_seed42')
        elif view=='tv':
            d=(base/'O2_M3ED_Audio_20261214'/f'TV{ds[-1]}_42' if m3 else base/'O2_CSSViews_20261215'/f'{ds}_tv_42')
        path=d/'best.pt' if m3 else (d if view=='tav' else d/'fit')/'best_test.pt'
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if view!='tav':
            assert sha==json.loads((jobs/f'{ds}_{view}_teacher/teachers.json').read_text())['teachers'][2]
        if m3:
            net=run.O2('m3ed_is10' if ds=='f1' else 'm3ed')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        else:
            net=kd.reload_model(cfg,path)
        if view!='tav':
            mask_net(net,view)
        net.eval()
        if m3:
            records=json.loads((d/'metrics.json').read_text())
            assert abs(run.score(net,rows,'cpu')['wf1']-max(r['wf1'] for r in records['val']))<1e-5
            bank=run.cache([net],rows,'cpu')
            assert list(bank)==keys
            p=torch.cat(list(bank.values()),1)[0]
        else:
            probs,labels=[],[]
            for b in kd.loader(cfg,'test'):
                probs.append(net(b)['logits'][b['umask']].softmax(-1))
                labels.append(b['labels'][b['umask']])
            p=torch.cat(probs)
            assert torch.equal(torch.cat(labels),y)
            if view=='tav':
                np.testing.assert_allclose(p.numpy(),ref['p'][:,0],atol=1e-6)
        assert len(p)==len(y)
        meta[view]=p.numpy()
        meta[view+'_hash']=sha
        print(ds,view,len(y),flush=True)
np.savez(out/f'{ds}.npz',y=y.numpy(),**meta)
