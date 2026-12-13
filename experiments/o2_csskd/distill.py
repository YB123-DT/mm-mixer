"""CSS-style joint KL and gradient weighting for the causal O2 backbone."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import minimize

def attach(model,cfg,mode):
    assert cfg.causal and cfg.dataset=='iemocap'
    assert mode in ('aux','kd','pgm','weighted')
    model.kd_mode=mode
    with torch.random.fork_rng(devices=[]):
        model.students=nn.ModuleList(nn.Sequential(nn.ReLU(),nn.Dropout(cfg.dropout),
                                       nn.Linear(cfg.dim,cfg.classes)) for _ in range(3))

def project(losses,shared):
    unit=[]
    for loss in losses:
        parts=torch.autograd.grad(loss,shared,retain_graph=True)
        g=torch.cat([v.reshape(-1) for v in parts])
        unit.append(g/(g.norm()+1e-8))
    g=torch.stack(unit)
    q=(g@g.T).cpu().numpy()
    res=minimize(lambda w:.5*w.dot(q.dot(w)),np.full(3,1/3),method='SLSQP',
                 bounds=[(0,1)]*3,constraints={'type':'eq','fun':lambda w:w.sum()-1})
    if not res.success or abs(res.x.sum()-1)>1e-5:
        raise RuntimeError(res.message)
    return g.new_tensor(res.x)

def terms(model,out,labels):
    valid=out['umask'].bool()
    z=out['logits'][valid]
    y=labels[valid]
    w=None
    if model.kd_mode=='weighted':
        w=z.new_tensor([.086747,.144406,.227883,.160585,.127711,.252668]).reciprocal()
    main=F.cross_entropy(z,y,weight=w)
    aux=kl=z.new_zeros(())
    teacher=z.softmax(-1)
    for i,head in enumerate(model.students):
        # CSS uses utterance validity. In O2 unavailable slots are fixed zeros.
        student=head(out['hidden'][:,:,i])[valid]
        aux=aux+F.cross_entropy(student,y,weight=w)
        kl=kl+F.kl_div(student.log_softmax(-1),teacher,reduction='batchmean')
    return main,aux,kl

def objective(model,out,labels):
    losses=terms(model,out,labels)
    if model.kd_mode in ('pgm','weighted'):
        shared=[p for name,p in model.named_parameters() if name.startswith(('projections.','blocks.')) and p.requires_grad]
        weights=project(losses,shared)
    else:
        weights=losses[0].new_tensor([1.,1.,float(model.kd_mode=='kd')])
        weights=weights/weights.sum()
    return weights@torch.stack(losses),weights
