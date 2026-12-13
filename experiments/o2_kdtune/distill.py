"""CSS-style joint KL and schedule controls for the causal O2 backbone."""
import torch
from torch import nn
import torch.nn.functional as F
def attach(model,cfg,mode):
    assert cfg.causal and cfg.dataset=='iemocap'
    assert mode in ('kd','early','decay','detach','available')
    model.kd_mode=mode
    with torch.random.fork_rng(devices=[]):
        model.students=nn.ModuleList(nn.Sequential(nn.ReLU(),nn.Dropout(cfg.dropout),
                                       nn.Linear(cfg.dim,cfg.classes)) for _ in range(3))

def terms(model,out,labels):
    valid=out['umask'].bool()
    z=out['logits'][valid]
    y=labels[valid]
    main=F.cross_entropy(z,y)
    aux=kl=z.new_zeros(())
    teacher=z.softmax(-1)
    if model.kd_mode=='detach':
        teacher=teacher.detach()
    for i,head in enumerate(model.students):
        student=head(out['hidden'][:,:,i])[valid]
        aux=aux+F.cross_entropy(student,y)
        if model.kd_mode=='available':
            mask=out['available'][:,:,i][valid]
            per=F.kl_div(student.log_softmax(-1),teacher,reduction='none').sum(-1)
            kl=kl+(per*mask).sum()/mask.sum().clamp_min(1)
        else:
            kl=kl+F.kl_div(student.log_softmax(-1),teacher,reduction='batchmean')
    return main,aux,kl

def objective(model,out,labels,epoch):
    losses=terms(model,out,labels)
    coef=1.
    if model.kd_mode=='early':
        coef=float(epoch<=10)
    elif model.kd_mode=='decay':
        coef=max(0.,(20-epoch)/19)
    weights=losses[0].new_tensor([1.,1.,coef])
    weights=weights/weights.sum()
    return weights@torch.stack(losses),weights
