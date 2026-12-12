"""Filter only the six off-diagonal raw gradients in each M layer."""
import torch
import torch.nn.functional as F

def agreement(model,batch,output):
    names=[d[:5] for d in batch['dialogue_ids']]
    sessions=sorted(set(names))
    assert all(s in ('Ses01','Ses02','Ses03','Ses04') for s in sessions) and len(sessions)<=3
    valid=batch['umask'].bool()
    losses=F.cross_entropy(output['logits'][valid],batch['labels'][valid],reduction='none')
    params=[b.modality.mixer.weight for b in model.blocks]
    groups=[]
    for session in sessions:
        subset=torch.tensor([s==session for s in names],device=valid.device)
        g=subset[:,None].expand_as(valid)[valid]
        groups.append(torch.stack(torch.autograd.grad(losses[g].sum()/losses.numel(),params,retain_graph=True)))
    return params,torch.stack(groups)

@torch.no_grad()
def apply(params,grads):
    actual=torch.stack([p.grad for p in params])
    torch.testing.assert_close(grads.sum(0),actual,rtol=5e-4,atol=1e-5)
    off=~torch.eye(3,dtype=torch.bool,device=actual.device)
    conflict=(grads.amin(0)<0)&(grads.amax(0)>0)&off
    if len(grads)<3:
        conflict.zero_()
    for p,mask in zip(params,conflict):
        p.grad.masked_fill_(mask,0.)
    return [len(grads),*conflict[:,off].flatten().int().tolist()]
