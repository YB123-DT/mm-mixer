"""Offline test stratification only. Never imported by training."""
import json
import sys
from pathlib import Path
import torch
import kd

ds=sys.argv[1]
cfg=kd.setup(ds,0)
batches=list(kd.loader(cfg,'test'))
y=torch.cat([b['labels'][b['umask']] for b in batches])
meta=kd.read(Path('T1_A1',ds+'.json'))
choices=[]
with torch.no_grad():
    for seed in kd.SEEDS:
        root=Path('base',f'{ds}_O2_seed{seed}')
        path=root/'best_test.pt'
        assert kd.digest(path)==meta['teachers'][str(seed)]
        net=kd.reload_model(cfg,path)
        z=torch.cat([net(b)['logits'][b['umask']] for b in batches])
        ref=kd.read(root/'best_test_predictions.json')
        assert y.tolist()==ref['labels'] and z.argmax(1).tolist()==ref['predictions']
        z.scatter_(1,y[:,None],-torch.inf)
        choices.append(z.argmax(1))
same=(torch.stack(choices)==choices[0]).all(0)
print(json.dumps(dict(labels=y.tolist(),common=same.tolist())))
