"""Fixed 50-epoch O2 stage study, with evaluation kept outside training."""
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F
from . import kd
from experiments.o2_m3ed.run import load, batches, O2

STAGES=(5,10,20,30,50)
SETS=('meld','f1','f4')
SEEDS=kd.SEEDS


def dataset(ds,split):
    assert ds in SETS
    if ds=='meld':
        cfg=kd.setup('meld',0)
        loader=kd.loader(cfg,split)
        rows={}
        for k,b in zip(loader.dataset.dialogue_ids,loader.dataset):
            rows[k]=tuple(b[m] for m in ('t','a','v','qmask','labels'))
        assert len(rows)==(1152 if split=='train' else 280)
        return rows,cfg['pickle_sha256']
    root=Path('/data2/yb/datasets/M3ED/official')
    cfg=kd.read(Path('../O2_M3ED_20261213')/ds/'config.json')
    return load(root,root/cfg['pickle'])[split],cfg['sha256']


def model(ds):
    if ds=='meld':
        return kd.train.build_model(kd.train.MixerConfig(**kd.read(Path('base/meld_O2_seed0/config.json'))['model']))
    return O2('m3ed_is10' if ds=='f1' else 'm3ed')


def forward(net,b):
    z=net(b)
    return z['logits'] if isinstance(z,dict) else z


def fit(ds,stage,seed):
    assert stage in (0,*STAGES,'R1','R2','R3') and seed in SEEDS
    rows,sha=dataset(ds,'train')
    d=Path(f'{ds}_{stage}_{seed}')
    d.mkdir()
    cache=Path(f'{ds}_{stage}.pt')
    targets=torch.load(cache,weights_only=True) if stage else None
    if targets:
        assert list(targets)==list(rows)
        for k,(_,y) in targets.items():
            assert torch.equal(rows[k][-1],y)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net=model(ds).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=6.25e-5,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50)
    cfg=dict(dataset=ds,sha256=sha,seed=seed,teacher_epoch=50 if isinstance(stage,str) else stage,calibration=stage if isinstance(stage,str) else None,epochs=50,selection='last',
             temperature=1,kd_weight=int(bool(stage)),batch_size=32,lr=6.25e-5,weight_decay=1e-4,
             scheduler='cosine',clip=1.,torch=str(torch.__version__),cuda=torch.version.cuda,
             gpu=os.environ['CUDA_VISIBLE_DEVICES'],target_hash=kd.digest(cache) if stage else None)
    (d/'config.json').write_text(json.dumps(cfg,indent=2))
    for epoch in range(1,51):
        net.train()
        n=0
        total=0.
        for keys,b in batches(rows,'cuda',True):
            opt.zero_grad(set_to_none=True)
            mask=b['umask']
            z=forward(net,b)[mask]
            if stage:
                q=torch.cat([targets[k][0] for k in keys]).cuda()
                loss=F.kl_div(z.log_softmax(-1),q,reduction='batchmean')
            else:
                loss=F.cross_entropy(z,b['y'][mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(z)
            n+=len(z)
        assert n==(11098 if ds=='meld' else 17427)
        sched.step()
        if epoch==50 or (not stage and epoch in STAGES):
            torch.save(net.state_dict(),d/f'{epoch}.pt')
        print(epoch,n,total/n,flush=True)


if __name__=='__main__':
    fit(sys.argv[1],sys.argv[2] if sys.argv[2].startswith('R') else int(sys.argv[2]),int(sys.argv[3]))
