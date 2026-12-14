"""Session cross-fit and cyclic seen-session control. Test is accessed only by report."""
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
from . import kd

tr = kd.train
seeds = kd.SEEDS
stages = (10,20,40,60,100)
modes = ('R2','R3','finalRank','flat90','permRank','rank20','direct20','massTA','massAV','temp','difficulty','earlyTV','seen','oof','mixTV','massTV','shuffleTV',*(f'kd{e}' for e in stages))
cfg = kd.setup('iemocap',0)
ids = cfg['train_dialogue_ids']
session = {k:int(k[3:5]) for k in ids}
assert len(ids)==len(session)==120 and set(session.values())=={1,2,3,4}
assert all(k.startswith('Ses05') for k in cfg['test_dialogue_ids'])
data = kd.loader(cfg,'train').dataset


def build():
    return tr.build_model(tr.MixerConfig(**cfg['model']))


def restore(d):
    net=build()
    net.load_state_dict(torch.load(d/'final.pt',map_location='cpu',weights_only=True))
    return net.eval()


def fit(mode,seed):
    assert seed in seeds and mode in (*modes,'teacher','1','2','3','4')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device='cuda:0'
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uuid.startswith('GPU-')
    folder=Path(f'{mode}_{seed}')
    folder.mkdir()
    chosen=[i for i,k in enumerate(ids) if str(session[k])!=mode]
    train_ids=[ids[i] for i in chosen]
    target=None
    if mode in modes:
        target=torch.load(mode+'.pt',map_location='cpu',weights_only=True)
        assert list(target)==train_ids
    loader=tr.DataLoader(torch.utils.data.Subset(data,chosen),batch_size=32,shuffle=True,
                         collate_fn=tr.collate_dialogues)
    net=build().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
    sched=tr.make_lr_scheduler(opt,'cosine',100)
    info=dict(seed=seed,mode=mode,train_ids=train_ids,model=cfg['model'],gpu=uuid,torch=str(torch.__version__),
              cuda=torch.version.cuda,epochs=100,selection='last',batch_size=32,optimizer='AdamW',lr=.0005,
              weight_decay=.0001,scheduler='cosine',clip=1.,pickle_hash=cfg['pickle_sha256'],
              targets=kd.digest(mode+'.pt') if target else None)
    (folder/'config.json').write_text(json.dumps(info,indent=2))
    for epoch in range(1,101):
        net.train()
        total=count=0
        for b in loader:
            b=tr.move_batch(b,device)
            opt.zero_grad(set_to_none=True)
            mask=b['umask'].bool()
            logits=net(b)['logits'][mask]
            y=b['labels'][mask]
            if target is None:
                loss=F.cross_entropy(logits,y)
            else:
                p,labels=zip(*(target[k] for k in b['dialogue_ids']))
                assert torch.equal(torch.cat(labels),y.cpu())
                loss=F.kl_div(logits.log_softmax(-1),torch.cat(p).to(device),reduction='batchmean')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(y)
            count+=len(y)
        sched.step()
        if mode=='teacher' and epoch in stages and epoch!=100:
            torch.save(net.state_dict(),folder/f'epoch{epoch}.pt')
        print(epoch,total/count,count,flush=True)
    torch.save(net.state_dict(),folder/'final.pt')
    check=restore(folder)
    for a,b in zip(net.parameters(),check.parameters()):
        assert torch.equal(a.cpu(),b)


if __name__=='__main__':
    torch.set_num_threads(1)
    fit(sys.argv[1],int(sys.argv[2]))
