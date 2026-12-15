"""Replay the first five M3 epochs. Only the archived objective drives updates."""
import csv
import math
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from experiments.o2_m3ed import run
from mscr import Regularizer, PARAMS, digest, read


def replay(seed):
    src = Path(f'../f4_M3_{seed}')
    cfg = read(src/'baseline_config.json')
    raw = Path('/data2/yb/datasets/M3ED/official')
    assert digest(raw/cfg['pickle']) == cfg['sha256']
    data = run.load(raw,raw/cfg['pickle'])['train']
    with open(src/'sensitivity.csv') as f:
        archive = list(csv.DictReader(f))
    random.seed(seed)
    torch.manual_seed(seed)
    net = run.O2('m3ed').cuda()
    for name,module in net.named_modules():
        if isinstance(module,torch.nn.Dropout) and not name.endswith('attention_dropout'):
            module.p = cfg['dropout']
    reg = Regularizer(seed,math.ceil(len(data)/32),'M3')
    reg.attach(net)
    live = []
    def capture(block, args):
        if block.training:
            live.append(args[0])
    net.blocks[0].register_forward_pre_hook(capture)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,50)
    groups = {m:list(net.projections[m].parameters()) for m in 'tav'}
    groups.update(blocks=list(net.blocks.parameters()),head=list(net.classifier.parameters()))
    params = sum(groups.values(),[])
    sizes = [sum(p.numel() for p in group) for group in groups.values()]
    def grads(loss):
        raw = torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                          for p,g in zip(params,raw)]).split(sizes)
    with open('gradients.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed epoch batch layer ce dom syn ce_norm dom_ratio syn_ratio sum_ratio sum_cos'.split())
        for epoch in range(1,6):
            for step,(_,b) in enumerate(run.batches(data,'cuda',True,32)):
                opt.zero_grad(set_to_none=True)
                z=net(b)
                mask=b['umask']
                ce=F.cross_entropy(z[mask],b['y'][mask])
                penalty=reg(b['y'],mask)
                h=live.pop()
                dom,syn=reg.audit_terms
                # Chain the two derivatives through the pre-block projection once.
                def connected(term):
                    dh=torch.autograd.grad(term,reg.audit_input,retain_graph=True)[0]
                    return grads(term+(dh*h).sum())
                if step%5==0:
                    g0=grads(ce)
                    g1=connected(dom)
                    g2=connected(syn)
                    old=grads(penalty)
                    for name,x,u,v,r in zip(groups,g0,g1,g2,old):
                        if name in ('t','a','v'):
                            assert not r.any()
                        else:
                            torch.testing.assert_close(u+v,r,atol=1e-6,rtol=1e-4)
                        den=x.norm().clamp_min(1e-12)
                        vals=torch.stack([ce.detach(),dom.detach(),syn.detach(),den,
                             u.norm()/den,v.norm()/den,(u+v).norm()/den,
                             F.cosine_similarity(x,u+v,dim=0)])
                        assert vals.isfinite().all()
                        w.writerow([seed,epoch,step,name,*vals.tolist()])
                (ce+penalty).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            sched.step()
            with open('sensitivity.csv') as trace:
                row=list(csv.DictReader(trace))[-1]
            err=max(abs(float(row[k])-float(archive[epoch-1][k])) for k in row)
            print(epoch,err,flush=True)
            assert err<1e-5


if __name__=='__main__':
    torch.set_num_threads(1)
    replay(int(sys.argv[1]))
