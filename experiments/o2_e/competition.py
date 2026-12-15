"""Training-only controls for the teacher's strongest non-target emotion."""
import sys
import torch
from torch.nn import functional as F
import strength

MODES = {'release':1., 'change':.5, 'repeat':.3}
second = []


def pair(x, ids):
    return x.gather(1,ids)


def cost(z,y,q,mask,mode,extra=None):
    x = z[mask]
    t = y[mask]
    rival = q.masked_fill(F.one_hot(t,q.size(1)).bool(),-1).argmax(1)
    ids = torch.stack([t,rival],1)
    target = pair(q,ids)
    mass = target.sum(1)
    prob = target/mass[:,None]
    p = pair(x,ids).log_softmax(1)
    full = F.kl_div(x.log_softmax(1),q,reduction='batchmean')
    if mode=='release':
        # Drop the conditional KL only on the side that favors the annotation.
        allow = (prob[:,0]<.5) & (p[:,0].exp()>prob[:,0])
        penalty = -(mass*allow*F.kl_div(p,prob,reduction='none').sum(1)).mean()
    elif mode=='change':
        # Difference of log odds on the same pair across adjacent valid turns.
        prev = torch.zeros_like(mask)
        prev[:,1:] = mask[:,1:] & mask[:,:-1]
        valid = prev[mask]
        def difference(v):
            delta = pair(v-v.roll(1,0),ids)
            return delta[:,0]-delta[:,1]
        u = difference(x)
        v = difference(q.clamp_min(1e-12).log())
        penalty = (mass*valid*(torch.sigmoid(u/2)-torch.sigmoid(v/2)).square()).mean()
    else:
        assert mode=='repeat' and extra is not None
        b = extra[mask]
        full = .5*(full+F.kl_div(b.log_softmax(1),q,reduction='batchmean'))
        r = pair(b,ids).log_softmax(1)
        penalty = .5*(mass*((p.exp()-r.exp())*(p-r)).sum(1)).mean()
    return full+MODES[mode]*penalty


def objective(z,y,q,mask,mode):
    other = second.pop() if mode=='repeat' else None
    loss = cost(z,y,q,mask,mode,other)
    if not getattr(objective,'checked',False):
        assert loss>=-1e-5 and not second
        for grad in torch.autograd.grad(loss,[z] if other is None else [z,other],retain_graph=True):
            assert torch.isfinite(grad).all() and grad[mask].abs().sum()>0 and not grad[~mask].any()
        objective.checked=True
    return loss


def double_forward(cls):
    original = cls.forward
    def forward(self,*a,**kw):
        out = original(self,*a,**kw)
        if self.training and torch.is_grad_enabled():
            assert not second
            more = original(self,*a,**kw)
            second.append(more['logits'] if isinstance(more,dict) else more)
        return out
    cls.forward = forward


def check():
    torch.manual_seed(0)
    mask = torch.tensor([[True,True,False],[True,False,False]])
    y = torch.tensor([[0,1,-1],[2,-1,-1]])
    q = torch.tensor([[.1,.8,.1],[.4,.5,.1],[.2,.3,.5]],dtype=torch.double)
    x = torch.randn(2,3,3,dtype=torch.double)
    x[mask] = q.log()
    for mode in MODES:
        assert abs(cost(x,y,q,mask,mode,x))<1e-10
        z = torch.randn_like(x,requires_grad=True)
        r = torch.randn_like(x,requires_grad=True)
        assert torch.autograd.gradcheck(lambda a,b: cost(a,y,q,mask,mode,b),(z,r))
    x[0,0] = torch.tensor([.8,.1,.1]).log()
    assert abs(cost(x,y,q,mask,'release'))<1e-7
    print('Exact match, correction and finite differences passed',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    strength.FACTORS = MODES
    strength.objective = objective
    if sys.argv[1:]==['prepare']:
        check()
        strength.prepare(lambda mode,z: second.append(torch.randn_like(z,requires_grad=True)) if mode=="repeat" else None)
    else:
        ds,mode,s,task = sys.argv[1:]
        if mode=='repeat' and task=='train':
            if ds=='iemocap':
                import kd
                cfg=kd.setup(ds,int(s))
                with torch.random.fork_rng(devices=[]):
                    double_forward(type(kd.train.build_model(kd.train.MixerConfig(**cfg['model']))))
            else:
                import m3
                double_forward(m3.run.O2)
        strength.fit(ds,mode,int(s),task)
