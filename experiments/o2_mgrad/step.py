"""Project an actual descent step onto the intersection of two half-spaces."""
import torch


@torch.no_grad()
def feasible(d,r,h):
    # Exact active-set search for min ||s-d|| subject to s.r>=0 and s.h>=0.
    # Operate in double precision on a two-vector span. Zero normals are vacuous.
    d64=d.double()
    u,v=[x.double()/x.double().norm().clamp_min(1e-30) for x in (r,h)]
    a,b,c=(d64*u).sum(),(d64*v).sum(),(u*v).sum()
    if not bool((a<0)|(b<0)):
        return d
    if bool((a<0)&(b-a*c>=0)):
        out=d64-a*u
    elif bool((b<0)&(a-b*c>=0)):
        out=d64-b*v
    else:
        q=v-c*u
        q=q/q.norm().clamp_min(1e-30)
        out=d64-a*u-(d64*q).sum()*q
    return out.to(d.dtype)


@torch.no_grad()
def apply_step(parts,records):
    checks=[]
    for (p,r,h),(old,stats) in zip(parts,records):
        raw=old-p
        new=feasible(raw,r,h)
        if new is not raw:
            p.copy_(old-new)
        actual=old-p
        cosine=lambda a,b: (a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-20)
        checks.extend([cosine(r,raw),cosine(h,raw),cosine(r,actual),cosine(h,actual),
                       (actual-raw).norm()/raw.norm().clamp_min(1e-20)])
    return torch.stack(checks)
