"""Single-stage CE controls on the original causal O2 training recipes."""
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch.nn import functional as F
from experiments.o2_seedkd.cross_stage import kd, dataset, batches, model, forward, SEEDS

tr = kd.train
MODES = ('B1','B2','B3','B4')


def audio_drop(b, rng, rate=.1):
    ok = lambda k: b[k].norm(dim=-1)>1e-6
    eligible = b['umask'].bool() & ok('a') & (ok('t') | ok('v'))
    drop = eligible & (torch.rand(eligible.shape,device=eligible.device,generator=rng)<rate)
    x = dict(b,a=b['a'].masked_fill(drop[...,None],0.))
    if 'physical_available' in x:
        x['physical_available'] = x['physical_available'].clone()
        x['physical_available'][...,1] &= ~drop
    return x


def margin(h,head,z,y):
    # Same strongest joint rival as o2_kd_axes. Exclude classifier bias.
    competitor = z.detach().scatter(1,y[:,None],-torch.inf).argmax(1)
    diff = head.weight[y]-head.weight[competitor]
    return (diff*h).reshape(len(y),3,-1).sum(-1)


def penalty(m,active,mode):
    axes = {'B2':[1],'B3':[0],'B4':[0,1,2]}[mode]
    mask = active[:,axes]
    return .01*((m[:,axes]-2.).relu().square()*mask).sum()/mask.sum().clamp_min(1)


def build(ds):
    if ds=='iemocap':
        return tr.build_model(tr.MixerConfig(**kd.setup(ds,0)['model']))
    return model(ds)


def train(ds,mode,seed):
    assert mode in MODES and seed in SEEDS
    folder = Path(f'{ds}_{mode}_{seed}')
    folder.mkdir()
    iem = ds=='iemocap'
    if iem:
        cfg = kd.setup(ds,0)
        data = kd.loader(cfg,'train').dataset
        sha = cfg['pickle_sha256']
        loader = tr.DataLoader(torch.utils.data.Subset(data,range(len(data))),batch_size=32,
                               shuffle=True,collate_fn=tr.collate_dialogues)
    else:
        rows,sha = dataset(ds,'train')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator(device='cuda').manual_seed(20250+seed)
    net = build(ds).cuda()
    epochs,lr = (100,.0005) if iem else (50,6.25e-5)
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    cache = []
    if mode!='B1':
        net.classifier.register_forward_pre_hook(lambda module,x:cache.append(x[0]))
    info = dict(ds=ds,mode=mode,seed=seed,epochs=epochs,lr=lr,weight_decay=.0001,
                batch_size=32,optimizer='AdamW',clip=1,schedule='cosine',sha256=sha,
                audio_extra=.1 if mode=='B1' else 0,cap=2,weight=.01 if mode!='B1' else 0,
                torch=str(torch.__version__),cuda=torch.version.cuda,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    (folder/'config.json').write_text(json.dumps(info,indent=2))
    for epoch in range(1,epochs+1):
        stream = (tr.move_batch(b,'cuda') for b in loader) if iem else (b for _,b in batches(rows,'cuda',True))
        count = 0
        total = np.zeros(2)
        for b in stream:
            opt.zero_grad(set_to_none=True)
            mask = b['umask'].bool()
            y = b['labels' if iem else 'y'][mask]
            z = forward(net,audio_drop(b,rng) if mode=='B1' else b)[mask]
            ce = F.cross_entropy(z,y)
            reg = ce.new_zeros(())
            if mode!='B1':
                h = cache.pop()[mask]
                active = h.detach().reshape(len(y),3,-1).ne(0).any(-1)
                reg = penalty(margin(h,net.classifier,z,y),active,mode)
            (ce+reg).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            count += len(y)
            total += np.array([ce.item(),reg.item()])*len(y)
        scheduler.step()
        assert count=={'iemocap':5810,'meld':11098,'f1':17427,'f4':17427}[ds]
        if epoch in (epochs//5,epochs):
            torch.save(net.state_dict(),folder/f'{epoch}.pt')
        print(epoch,count,*(total/count),flush=True)


def check():
    torch.manual_seed(0)
    b = dict(umask=torch.tensor([[True, True, False]]),a=torch.ones(1,3,2),
             t=torch.tensor([[[1.],[0.],[1.]]]),v=torch.zeros(1,3,1))
    assert audio_drop(b,None,1.)['a'][0,:,0].tolist()==[0,1,1]
    h = torch.tensor([[4.,6.,0.],[3.,0.,9.]],requires_grad=True)
    head = torch.nn.Linear(3,2)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.,1.,1.],[0.,0.,0.]]))
    m = margin(h,head,head(h),torch.tensor([0,0]))
    torch.testing.assert_close(m,h)
    for mode,expected in [('B2',.16),('B3',.025),('B4',.175)]:
        r = penalty(m,h!=0,mode)
        torch.testing.assert_close(r,torch.tensor(expected))
        grad = torch.autograd.grad(r,h,retain_graph=True)[0]
        assert torch.isfinite(grad).all() and not grad[h==0].any()
        if mode=='B2':
            assert grad[0,1]>0 and not grad[:,[0,2]].any()
    print('dropout, margin and gradient checks passed')


if __name__=='__main__':
    if sys.argv[1]=='check':
        check()
    else:
        train(sys.argv[1],sys.argv[2],int(sys.argv[3]))
