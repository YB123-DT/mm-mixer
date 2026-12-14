"""Run from a fresh sibling of O2_M3ED_20261213 using archived M3ED peak code."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.o2_m3ed import run
from study import solve, stage


def read(p):
    return json.loads(p.read_text())


def reduce_tail(q, y, k):
    true = torch.nn.functional.one_hot(y, 7).bool()
    indices = q.masked_fill(true, -1).topk(k).indices
    keep = true.scatter(1, indices, True)
    tail = q.masked_fill(keep, 0).sum(1, keepdim=True)/(6-k)
    result = torch.where(keep, q, tail)
    assert torch.equal(result[keep], q[keep])
    torch.testing.assert_close(result.sum(1), torch.ones_like(result[:, 0]))
    return result


def prepare(ds, base, data, ref):
    teachers = []
    for s in run.SEEDS:
        model = run.O2('m3ed_is10' if ds == 'f1' else 'm3ed').cuda()
        model.load_state_dict(torch.load(base/f'ce_{s}/best.pt',map_location='cpu',weights_only=True))
        teachers.append(model.eval())
    bank = run.cache(teachers,data['train'],'cuda')
    p = torch.cat(list(bank.values()),1)
    assert p.shape == (3,17427,7)
    digest = hashlib.sha256(p.numpy().tobytes()).hexdigest()
    assert digest == ref['target_sha256'], digest
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
    torch.save(bank,ds+'.pt')
    print(ds,digest,flush=True)


def train(ds, mode, seed, cfg, data, dest, fixed=None, loss_fn=None):
    source = Path(ds+'.pt') if fixed is None else Path(__file__).resolve().parent/(ds+'.pt')
    p = torch.load(source,weights_only=True)
    assert list(p) == list(data['train'])
    all_p = torch.cat(list(p.values()),1)
    assert hashlib.sha256(all_p.numpy().tobytes()).hexdigest() == cfg['target_sha256']
    if fixed is None:
        y = torch.cat([r[-1] for r in data['train'].values()])
        mean = all_p.mean(0)
        targets = torch.stack([reduce_tail(mean,y,k) for k in (1,2,3)]+[mean])
        bank = p if mode=='E1' else dict(zip(p,targets.split([a.shape[1] for a in p.values()],1)))
        schedule = {'E2':[0,1,3],'E3':[0,1,3],'E4':[1]*3,'E5':[2]*3}
        cfg.update(seed=seed, method=mode, gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                   exposure='batch cap 2/3' if mode=='E1' else [schedule[mode][stage(i,50,mode)] for i in range(1,51)])
    else:
        bank = fixed
        assert list(bank)==list(p)
        cfg.update(seed=seed, method=mode, gpu=os.environ['CUDA_VISIBLE_DEVICES'],exposure=[0]*50)
    (dest/'config.json').write_text(json.dumps(cfg,indent=2))
    curve, weights = [], []

    def criterion(z, labels, q, mask, weight):
        assert weight == 1.
        if mode == 'E1':
            w = solve(q[:,mask].permute(1,2,0),z[mask].detach().softmax(-1))
            assert min(w)>=-1e-9 and max(w)<=2/3+1e-9 and abs(w.sum()-1)<1e-9
            weights.append(w)
            target = (q * q.new_tensor(w)[:,None,None,None]).sum(0)
        else:
            target = q[cfg['exposure'][len(curve)]]
        loss = run.pure_kd(z,target[None],mask)
        if not curve and not getattr(criterion,'checked',False):
            grad = torch.autograd.grad(loss,z,retain_graph=True)[0]
            torch.testing.assert_close(grad[mask], (z[mask].softmax(-1)-target[mask])/mask.sum())
            assert not grad[~mask].any()
            criterion.checked = True
        return loss

    def observe(net, epoch):
        assert epoch == len(curve)+1
        val = run.score(net,data['test'],'cuda')
        if not curve or val['wf1'] > max(x['wf1'] for x in curve):
            torch.save(net.state_dict(),dest/'test_peak.pt')
        curve.append(val)

    run.mixed_kd = criterion if loss_fn is None else loss_fn
    model = run.fit(data,bank,seed,'cuda',50,dest,epoch_hook=observe)
    record = read(dest/'metrics.json')
    assert len(curve) == 50 and record['test'] == curve[record['epoch']-1]
    i = max(range(50),key=lambda j:curve[j]['wf1'])
    model.load_state_dict(torch.load(dest/'test_peak.pt',map_location='cpu',weights_only=True))
    assert run.score(model,data['test'],'cuda') == curve[i]
    if weights:
        np.savetxt(dest/'weights.csv',weights,delimiter=',')
    (dest/'verified.json').write_text(json.dumps(dict(seed=seed,epoch=i+1,**curve[i],
        val_epoch=record['epoch'],val_selected=record['test']['wf1'],test_curve=[r['wf1'] for r in curve])))


if __name__ == '__main__':
    ds, method, s = sys.argv[1:]
    assert ds in ('f1','f4') and int(s) in run.SEEDS
    base = Path('../O2_M3ED_20261213')/ds
    ref = read(Path(f'../O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_{s}/config.json'))
    root = Path('/data2/yb/datasets/M3ED/official')
    data = run.load(root,root/ref['pickle'])
    if method=='prepare':
        prepare(ds,base,data,ref)
    else:
        train(ds,method,int(s),ref,data,Path('_'.join(sys.argv[1:])))
