"""Joint training. No tests until both fixed checkpoints are written."""
import csv
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch
from sklearn.metrics import f1_score
from .model import ParallelO2
from experiments.o2_seedkd.cross_stage import dataset, batches, kd


def load(ds, split):
    if ds=='meld':
        return dataset(ds,split)
    cfg = kd.setup(ds,0)
    data = kd.loader(cfg,split).dataset
    return {k:tuple(b[m] for m in ('t','a','v','qmask','labels'))
            for k,b in zip(data.dialogue_ids,data)},cfg['pickle_sha256']


def run(ds,mode,seed):
    folder = Path(f'{ds}_{mode}_{seed}')
    folder.mkdir()
    train,sha = load(ds,'train')
    epochs,lr = (100,5e-4) if ds=='iemocap' else (50,6.25e-5)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ParallelO2(ds,mode).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    cfg = dict(dataset=ds,mode=mode,seed=seed,epochs=epochs,lr=lr,wd=.0001,batch=32,
               optimizer='AdamW',loss='CE',clip=1,scheduler='cosine',sha256=sha,
               params=sum(p.numel() for p in net.parameters()),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
               torch=str(torch.__version__),cuda=torch.version.cuda)
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    for epoch in range(1,epochs+1):
        count = 0
        for _,b in batches(train,'cuda',True):
            mask = b['umask']
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(b)[mask],b['y'][mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            count += int(mask.sum())
        assert count == (5810 if ds=='iemocap' else 11098)
        sched.step()
        if epoch in (epochs//5,epochs):
            torch.save(net.state_dict(),folder/f'{epoch}.pt')
        print(epoch,count,loss.item(),flush=True)
    rows,_ = load(ds,'test')
    with torch.inference_mode(), (folder/'metrics.csv').open('x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','mode','seed','epoch','params','wf1','acc','macro','sha256'])
        for epoch in (epochs//5,epochs):
            path = folder/f'{epoch}.pt'
            net = ParallelO2(ds,mode).cuda().eval()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            pred,y = [],[]
            for _,b in batches(rows,'cuda'):
                m = b['umask']
                z = net(b)[m]
                assert torch.isfinite(z).all()
                pred.extend(z.argmax(1).tolist())
                y.extend(b['y'][m].tolist())
            assert len(y)==(1623 if ds=='iemocap' else 2610)
            w.writerow([ds,mode,seed,epoch,cfg['params'],100*f1_score(y,pred,average='weighted'),
                        100*np.mean(np.equal(y,pred)),100*f1_score(y,pred,average='macro'),kd.digest(path)])


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
