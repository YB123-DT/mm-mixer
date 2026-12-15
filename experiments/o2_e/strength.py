"""Change only the coefficient of the conditional non-target KL."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
FACTORS = {'half':.5,'double':2.,'quad':4.,'unit':None}


def objective(z, y, q, mask, mode):
    logits = z[mask]
    gt = F.one_hot(y[mask],q.size(-1)).bool()
    other = ~gt
    v = logits[other].reshape(len(q),-1)
    u = q[other].reshape_as(v)
    r = u.sum(-1)
    teacher = u/r[:,None].clamp_min(torch.finfo(u.dtype).tiny)
    cond = F.kl_div(v.log_softmax(-1),teacher,reduction='none').sum(-1)
    delta = 1-r if mode=='unit' else (FACTORS[mode]-1)*r
    full = F.kl_div(logits.log_softmax(-1),q,reduction='batchmean')
    result = full + (delta*cond).mean()
    if not getattr(objective,'checked',False):
        assert (r>0).all() and not q.requires_grad
        torch.testing.assert_close(q.sum(1),torch.ones_like(r))
        # Independent chain rule and analytic masked logit gradient on first batch.
        binary = torch.stack((logits[gt],v.logsumexp(1)),1)
        t = torch.stack((q[gt],r),1)
        main = F.kl_div(binary.log_softmax(1),t,reduction='batchmean')
        torch.testing.assert_close(full,main+(r*cond).mean(),atol=2e-6,rtol=1e-5)
        grad = torch.autograd.grad(result,z,retain_graph=True)[0]
        expected = logits.softmax(1)*q.sum(1,keepdim=True)-q
        expected[other] += (delta[:,None]*(v.softmax(1)-teacher)).flatten()
        torch.testing.assert_close(grad[mask],expected/len(q),atol=1e-7,rtol=1e-5)
        assert not grad[~mask].any()
        objective.checked = True
    return result


def fit(ds,mode,seed,task):
    info = json.loads(Path(ds+'.json').read_text())
    assert info['method']==mode and info['factor']==FACTORS[mode]
    if ds=='iemocap':
        import kd
        kd.ALPHA=1.
        def distill(output,labels,auxiliary_weight,class_weights=None):
            assert class_weights is None
            mask,q = output['target']
            return {'loss':objective(output['logits'],labels,q,mask,mode)}
        kd.distill = distill
        kd.run(task,ds,seed)
    else:
        import m3
        assert ds=='f4' and task=='train'
        cfg = m3.read(ROOT.parent/f'O2_M3ED_F4Peak_20261214/peak1.0_{seed}/config.json')
        assert cfg['target_sha256']==info['cache']
        cfg['conditional']=info
        root = Path('/data2/yb/datasets/M3ED/official')
        data = m3.run.load(root,root/cfg['pickle'])
        bank = torch.load(ROOT/'f4.pt',weights_only=True)
        def criterion(z,labels,q,mask,weight):
            assert weight==1.
            return objective(z,labels,q.mean(0)[mask],mask,mode)
        m3.train(ds,mode,seed,cfg,data,Path.cwd(),bank,criterion)


def prepare(before_check=None):
    from agreement import inputs
    for ds,p,y,_ in inputs():
        src = ROOT.parent/'O2_KDHigh_20261213/iemocap/T1_A1'
        q = p.mean(1)
        r = q.masked_fill(F.one_hot(y,q.size(-1)).bool(),0).sum(1)
        assert (r>0).all()
        if ds=='iemocap':
            meta = json.loads((src/'iemocap.json').read_text())
            meta['source_cache']=meta['cache']
            original = torch.load(src/'iemocap.pt',weights_only=False)
            torch.testing.assert_close(q,torch.cat([a for a,b in original.values()]),atol=0,rtol=0)
        else:
            meta = dict(cache=json.loads((ROOT.parent/'O2_M3ED_F4Peak_20261214/peak1.0_0/config.json').read_text())['target_sha256'])
        print(ds,len(r),r.mean().item(),r.median().item(),r.min().item(),flush=True)
        for mode,factor in FACTORS.items():
            objective.checked=False
            z = torch.randn(1,len(q),q.size(-1),requires_grad=True)
            if before_check is not None:
                before_check(mode,z)
            objective(z,y[None],q,torch.ones_like(y[None],dtype=torch.bool),mode).backward()
            assert torch.isfinite(z.grad).all()
            for seed in (0,1,42):
                d = ROOT/f'{ds}_{mode}_{seed}'
                d.mkdir()
                if ds=='iemocap':
                    for name in ('code','source_commit.txt','base','iemocap.pt'):
                        (d/name).symlink_to(src/name)
                    (d/'runs').mkdir()
                (d/f'{ds}.json').write_text(json.dumps(dict(meta,method=mode,factor=factor,
                    mean_mass=r.mean().item(),median_mass=r.median().item()),indent=2))
                (d/'ready').touch()
    (ROOT/'prep_done').touch()


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]==['prepare']:
        prepare()
    else:
        ds,mode,s,task=sys.argv[1:]
        fit(ds,mode,int(s),task)
