"""Train with archived O2 data. Usage: beta.py dataset mode seed check|train|verify."""
import argparse
import math
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import kd
from dialogue_mixer import nonlinear_training

ds, mode, seed, action = sys.argv[1:]
seed = int(seed)
assert ds in ('iemocap','meld') and mode in ('B2','B3','B4') and seed in kd.SEEDS
dest = Path(f'{ds}_{mode}_{seed}').resolve()
os.chdir(ds)
cfg = kd.setup(ds,seed)
meta = kd.read(Path('T1_A1',ds+'.json'))
assert meta['temperature'] == meta['alpha'] == 1
assert not set(cfg['train_dialogue_ids']).intersection(cfg['test_dialogue_ids'])
C = len(cfg['classes'])
gamma = (C-1)/2
beta_lr = .01


class Precision(nn.Module):
    def __init__(self):
        super().__init__()
        if mode=='B4':
            self.map = nn.Linear(2*C+1,1)
            nn.init.zeros_(self.map.weight)
            nn.init.zeros_(self.map.bias)
        else:
            self.offset = nn.Parameter(torch.zeros(3 if mode=='B3' else 1))

    def forward(self,p):
        if mode=='B4':
            entropy = -torch.special.xlogy(p,p).sum(-1,keepdim=True)/math.log(C)
            features = torch.cat((p,(p-p.mean(1,keepdim=True)).abs(),entropy),-1)
            raw = self.map(features).squeeze(-1)
        else:
            raw = self.offset
        return F.softplus(raw+math.log(math.expm1(1))) + 1e-8


def loss(z,y,p,beta):
    target = p.mean(1,keepdim=True) if mode=='B2' else p
    kl = F.kl_div(z.log_softmax(-1)[:,None,:].expand_as(target),target,reduction='none').sum(-1)
    return .5*(F.cross_entropy(z,y)+(beta*kl-gamma*beta.log()).mean())


def bank():
    assert kd.digest('train_T3.pt') == meta['replay']
    src = Path('T1_A1',ds+'.pt')
    assert kd.digest(src)==meta['cache']
    raw = torch.load('train_T3.pt',map_location='cpu',weights_only=True)
    p,y = (raw['p'],raw['y']) if ds=='meld' else (raw[0],raw[2])
    old = torch.load(src,map_location='cpu',weights_only=False)
    assert list(old)==cfg['train_dialogue_ids'] and p.shape==(len(y),3,C)
    probs,labels = zip(*old.values())
    torch.testing.assert_close(torch.cat(probs),p.mean(1))
    assert torch.equal(torch.cat(labels),y) and p.min()>=0
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
    sizes=list(map(len,labels))
    return dict(zip(old,zip(p.split(sizes),y.split(sizes))))


def verify():
    state = kd.read(dest/'status.json')
    assert state['state']=='complete' and state['epochs']==cfg['training']['epochs']
    net = kd.reload_model(cfg,dest/'best_test.pt')
    actual = kd.train.evaluate(net,kd.loader(cfg,'test'),'cpu')
    assert actual==kd.read(dest/'best_test_predictions.json')
    history = kd.read(dest/'history.json')
    assert len(history)==state['epochs'] and actual['weighted_f1']==max(r['weighted_f1'] for r in history)
    print('verified',dest,flush=True)


def main():
    if action=='verify':
        return verify()
    targets = bank()
    with torch.random.fork_rng(devices=[]):
        precision = Precision()
    if action=='check':
        p,y = next(iter(targets.values()))
        z = torch.randn(len(y),C,requires_grad=True)
        b = precision(p)
        torch.testing.assert_close(b,torch.ones_like(b))
        val = loss(z,y,p,b)
        ref = .5*(F.cross_entropy(z,y)+F.kl_div(z.log_softmax(-1),p.mean(1),reduction='batchmean'))
        torch.testing.assert_close(torch.autograd.grad(val,z,retain_graph=True)[0],torch.autograd.grad(ref,z)[0])
        val.backward()
        opt = torch.optim.AdamW(precision.parameters(),lr=beta_lr)
        opt.step()
        assert not torch.equal(precision(p),b) and torch.isfinite(precision(p)).all()
        print(ds,mode,'passed')
        return
    assert action=='train'
    base = kd.train.build_model
    make = nonlinear_training.make_optimizer

    evaluate = kd.train.evaluate
    def record(net,loader,device):
        result = evaluate(net,loader,device)
        with torch.no_grad():
            p = torch.cat([t[0] for t in targets.values()]).to(device)
            b = precision(p).cpu()
            with (dest/'precision.log').open('a') as f:
                print(*b.reshape(-1,b.shape[-1]).mean(0).tolist(),b.min().item(),b.max().item(),file=f)
        return result
    kd.train.evaluate = record

    def attach(model,inputs,out):
        if model.training:
            batch = inputs[0]
            probs,labels = zip(*(targets[k] for k in batch['dialogue_ids']))
            mask = batch['umask']
            assert torch.equal(batch['labels'][mask].cpu(),torch.cat(labels))
            out['teacher'] = (mask,torch.cat(probs).to(mask.device))

    def build(config):
        net = base(config)
        net.register_forward_hook(attach)
        return net

    def optimizer(model,**kw):
        opt,policy = make(model,**kw)
        precision.to(next(model.parameters()).device)
        opt.add_param_group(dict(params=precision.parameters(),lr=beta_lr,weight_decay=0.))
        return opt,policy

    def objective(out,labels,auxiliary_weight,class_weights=None):
        assert class_weights is None
        mask,p = out['teacher']
        return dict(loss=loss(out['logits'][mask],labels[mask],p,precision(p)))

    kd.train.build_model = build
    nonlinear_training.make_optimizer = optimizer
    kd.train.dialogue_loss = objective
    args = dict(cfg['training'],output=str(dest),beta_mode=mode,beta_lr=beta_lr,
                beta_gamma=gamma,teacher_cache=meta,torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda,host_uuid=os.getenv('CUDA_VISIBLE_DEVICES'))
    kd.train.run_training(argparse.Namespace(**args),kd.train.MixerConfig(**cfg['model']))


if __name__=='__main__':
    main()
