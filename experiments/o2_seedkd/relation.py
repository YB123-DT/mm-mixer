"""O2 KD with strictly lower-triangular, within-dialogue probability Grams."""
import csv
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch.nn import functional as F
from . import kd

tr = kd.train
MODES = ('kd','mean_first','gram_first')


def gram(p):
    return p @ p.transpose(-1,-2)


def loss(z, valid, t, mode):
    # t: batch x teacher x utterance x class
    q = t.mean(1)
    kl = F.kl_div(z[valid].log_softmax(-1),q[valid],reduction='batchmean')
    if mode=='kd':
        return kl,kl.new_zeros(())
    target = gram(q) if mode=='mean_first' else gram(t).mean(1)
    pairs = (valid[:,None,:] & valid[:,:,None]).tril(-1)
    diff = gram(z.softmax(-1))-target
    rel = diff.square().masked_fill(~pairs,0.).sum()/pairs.sum().clamp_min(1)
    return kl,rel


def test():
    torch.manual_seed(7)
    p = torch.randn(3,3,5,6,dtype=torch.double).softmax(-1)
    q = p.mean(1)
    torch.testing.assert_close(gram(p).mean(1)-gram(q),gram(p-q[:,None]).mean(1))
    m = torch.arange(5)[None,:]<torch.tensor([1,3,5])[:,None]
    z = torch.randn_like(q,requires_grad=True)
    for mode in MODES[1:]:
        _,r = loss(z,m,p,mode)
        values = []
        for i,n in enumerate([1,3,5]):
            for j in range(n):
                for k in range(j):
                    a = z[i,j].softmax(0) @ z[i,k].softmax(0)
                    b = (q[i,j] @ q[i,k] if mode=='mean_first' else
                         (p[i,:,j]*p[i,:,k]).sum(-1).mean())
                    values.append((a-b)**2)
        torch.testing.assert_close(r,torch.stack(values).mean())
        g = torch.autograd.grad(r,z)[0]
        assert torch.isfinite(g).all() and g.abs().sum()>0 and not g[~m].any()
        assert loss(z,m & (torch.arange(5)==0),p,mode)[1]==0
    print('pair tests passed')


def prepare(ds):
    src = Path('../O2_KDHigh_20261213')/ds
    cfg = kd.setup(ds,0)
    ids = cfg['train_dialogue_ids']
    assert not set(ids).intersection(cfg['test_dialogue_ids'])
    raw = torch.load(src/'train_T3.pt',weights_only=True,map_location='cpu')
    if ds=='meld':
        p,y = raw['p'],raw['y']
    else:
        p,_,y = raw
    meta = kd.read(src/'original'/f'{ds}.json')
    file = src/'original'/f'{ds}.pt'
    assert meta['cache']==kd.digest(file)
    cache = torch.load(file,weights_only=True,map_location='cpu')
    assert list(cache)==ids
    probs,labels = zip(*cache.values())
    assert torch.equal(y,torch.cat(labels))
    torch.testing.assert_close(p.mean(1),torch.cat(probs))
    for j,s in enumerate(kd.SEEDS):
        assert meta['teachers'][str(s)]==kd.digest(src/'base'/f'{ds}_O2_seed{s}'/'best_test.pt')
        solo = torch.load(src/f'source/s{s}/{ds}.pt',weights_only=True,map_location='cpu')
        torch.testing.assert_close(p[:,j],torch.cat([solo[k][0] for k in ids]))
    bank = dict(zip(ids,zip(p.split(list(map(len,labels))),labels)))
    diffs,base = [],[]
    for a,_ in bank.values():
        x = a.double().transpose(0,1)
        avg = gram(x.mean(0))
        delta = gram(x).mean(0)-avg
        torch.testing.assert_close(delta,gram(x-x.mean(0)).mean(0))
        keep = torch.ones_like(avg,dtype=torch.bool).tril(-1)
        diffs.append(delta[keep])
        base.append(avg[keep])
    d = torch.cat(diffs)
    torch.save(bank,ds+'.pt')
    meta.update(n=len(y),pairs=len(d),sha256=kd.digest(ds+'.pt'),mean_abs=d.abs().mean().item(),
                rms=d.square().mean().sqrt().item(),p95=d.abs().quantile(.95).item(),
                above_01=(d.abs()>.01).double().mean().item(),base_rms=torch.cat(base).square().mean().sqrt().item())
    Path(ds+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(ds,meta)


def run(ds,mode,seed):
    assert mode in MODES and seed in kd.SEEDS
    cfg = kd.setup(ds,seed)
    args = cfg['training']
    meta = kd.read(Path(ds+'.json'))
    assert kd.digest(ds+'.pt')==meta['sha256']
    bank = torch.load(ds+'.pt',weights_only=True,map_location='cpu')
    dst = Path(f'{ds}_{mode}_{seed}')
    dst.mkdir()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = kd.loader(cfg,'train').dataset
    loader = tr.DataLoader(data,batch_size=32,shuffle=True,collate_fn=tr.collate_dialogues)
    net = tr.build_model(tr.MixerConfig(**cfg['model'])).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=args['lr'],weight_decay=args['weight_decay'])
    epochs = args['epochs']
    scheduler = tr.make_lr_scheduler(opt,'cosine',epochs)
    record = dict(ds=ds,mode=mode,seed=seed,epochs=epochs,lr=args['lr'],wd=args['weight_decay'],
                  batch=32,clip=1,schedule='cosine',optimizer='AdamW',temperature=1,relation_weight=int(mode!='kd'),
                  data=cfg['pickle_sha256'],targets=meta['sha256'],model=cfg['model'],
                  torch=str(torch.__version__),cuda=torch.version.cuda,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    (dst/'config.json').write_text(json.dumps(record,indent=2))
    for epoch in range(1,epochs+1):
        total = np.zeros(2)
        n = 0
        for b in loader:
            teacher,y = zip(*(bank[k] for k in b['dialogue_ids']))
            assert torch.equal(torch.cat(y),b['labels'][b['umask']])
            t = torch.nn.utils.rnn.pad_sequence(teacher,batch_first=True).transpose(1,2).cuda()
            b = tr.move_batch(b,'cuda')
            opt.zero_grad(set_to_none=True)
            z = net(b)['logits']
            kl,r = loss(z,b['umask'].bool(),t,mode)
            (kl+r).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            n += sum(map(len,y))
            total += [kl.item(),r.item()]
        assert n==meta['n']
        scheduler.step()
        if epoch in (epochs//2,epochs):
            torch.save(net.state_dict(),dst/f'{epoch}.pt')
        print(epoch,*(total/len(loader)),flush=True)
    with (dst/'scores.csv').open('x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','mode','seed','epoch','wf1','acc','sha256'])
        for epoch in (epochs//2,epochs):
            path = dst/f'{epoch}.pt'
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            out = tr.evaluate(net.eval(),kd.loader(cfg,'test'),'cuda')
            w.writerow([ds,mode,seed,epoch,100*out['weighted_f1'],100*out['accuracy'],kd.digest(path)])


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        test()
        for ds in ('iemocap','meld'):
            prepare(ds)
    else:
        run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
