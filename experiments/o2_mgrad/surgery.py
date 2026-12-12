"""Training-only intervention for shared M-axis value maps."""
import torch
import torch.nn.functional as F


def paired_text(model,batch):
    # Both forwards draw the same modality-dropout random tensors (even
    # for single available slots), followed by identically shaped dropout.
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        text=dict(batch,a=torch.zeros_like(batch['a']),v=torch.zeros_like(batch['v']))
        result=model(text)
        assert result['available'][...,0][batch['umask'].bool()].all()
        return result['logits'].argmax(-1)


def split_grads(model,batch,output,text):
    mask=batch['umask'].bool()
    y=batch['labels'][mask]
    z=output['logits'][mask]
    eligible=output['available'][...,0][mask]
    t=text[mask]==y
    full=z.detach().argmax(-1)==y
    groups=(eligible & ~t & full, eligible & t & ~full)
    params=[block.modality.value.weight for block in model.blocks]
    losses=F.cross_entropy(z,y,reduction='none')/len(y)
    grads=[torch.autograd.grad(losses[g].sum(),params,retain_graph=True) for g in groups]
    counts=torch.stack([mask.sum(),eligible.sum(),groups[0].sum(),groups[1].sum()])
    return counts, list(zip(params,*grads))


def cosine(a,b):
    return (a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-20)


def project(g,r,h):
    # Symmetric PCGrad on the two groups, measured against original gradients.
    dot=(r*h).sum().clamp_max(0)
    correction=-dot*(r/r.square().sum().clamp_min(1e-20)+h/h.square().sum().clamp_min(1e-20))
    candidate=g+correction
    norm=candidate.norm()
    return torch.where((dot<0)&(norm>1e-12),candidate*(g.norm()/norm.clamp_min(1e-12)),g)


@torch.no_grad()
def intervene(parts,mode):
    assert mode in ('audit','project')
    records=[]
    for p,r,h in parts:
        g=p.grad
        new=project(g,r,h)
        stats=[cosine(r,h),cosine(r,g),cosine(h,g),cosine(r,new),cosine(h,new),
               (new-g).norm()/g.norm().clamp_min(1e-20)]
        records.append((p.detach().clone(),stats))
        if mode=='project':
            g.copy_(new)
    return records


@torch.no_grad()
def record(counts,parts,records):
    columns=[counts.float()]
    for (p,r,h),(old,stats) in zip(parts,records):
        descent=old-p
        columns.append(torch.stack(stats+[cosine(r,descent),cosine(h,descent)]))
    return torch.cat(columns)
