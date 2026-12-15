"""Training-only controls for the teacher's strongest non-target emotion."""
import sys
import torch
from torch.nn import functional as F
import strength

MODES = {'release':1., 'change':.5, 'repeat':.3}
VIEWS = {'twice':0., 'pairmean':1., 'mixture':1.}
HARD = {'uniform':.5, 'errors':.5, 'boundary':.5}
DOUBLE = {'repeat', *VIEWS}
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
    if mode in ('agree','stop'):
        wrong = (q.argmax(1)!=t)
        pred = x.detach().argmax(1)
        active = wrong & (pred==rival if mode=='agree' else pred!=t)
        # Shift only enough mass to put the annotation level with the strongest rival.
        delta = .5*(target[:,1]-target[:,0]).clamp_min(0)*active
        adjusted = q.scatter_add(1,ids,torch.stack([delta,-delta],1))
        return F.kl_div(x.log_softmax(1),adjusted,reduction='batchmean')
    if mode=='replace':
        wrong = q.argmax(1)!=t
        label = F.one_hot(t,q.size(1)).to(q)
        adjusted = torch.where(wrong[:,None],label,q)
        if not getattr(cost,'audited',False):
            assert torch.equal(adjusted[wrong],label[wrong])
            assert torch.equal(adjusted[~wrong],q[~wrong])
            cost.audited = True
        return F.kl_div(x.log_softmax(1),adjusted,reduction='batchmean')
    if mode in HARD:
        wrong = (q.argmax(1)!=t).to(q)
        alpha = MODES[mode] * (1. if mode=='uniform' else wrong)
        if mode=='boundary':
            # Move half the leading rival mass to y, leave the tail untouched.
            transfer = alpha*target[:,1]
            adjusted = q.scatter_add(1,ids,torch.stack([transfer,-transfer],1))
            return F.kl_div(x.log_softmax(1),adjusted,reduction='batchmean')
        ce = F.cross_entropy(x,t,reduction='none')
        soft = F.kl_div(x.log_softmax(1),q,reduction='none').sum(1)
        return ((1-alpha)*soft+alpha*ce).mean()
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
        assert mode in DOUBLE and extra is not None
        b = extra[mask]
        full = .5*(full+F.kl_div(b.log_softmax(1),q,reduction='batchmean'))
        if mode=='mixture':
            logs = torch.stack([x.log_softmax(1),b.log_softmax(1)])
            avg = logs.logsumexp(0)-logs.new_tensor(2.).log()
            return F.kl_div(avg,q,reduction='batchmean')
        r = pair(b,ids).log_softmax(1)
        if mode=='pairmean':
            # Keep the usual KL for the pair mass and all other emotions.
            # Match the conditional mean over views only inside the rival pair.
            avg = torch.logaddexp(p,r)-p.new_tensor(2.).log()
            return full+(mass*(prob*(.5*(p+r)-avg)).sum(1)).mean()
        if mode=='twice':
            return full
        penalty = .5*(mass*((p.exp()-r.exp())*(p-r)).sum(1)).mean()
    return full+MODES[mode]*penalty


def objective(z,y,q,mask,mode):
    other = second.pop() if mode in DOUBLE else None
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
        if mode not in HARD and mode not in ('replace','agree','stop'):
            assert abs(cost(x,y,q,mask,mode,x))<1e-10
        z = torch.randn_like(x,requires_grad=True)
        r = torch.randn_like(x,requires_grad=True)
        assert torch.autograd.gradcheck(lambda a,b: cost(a,y,q,mask,mode,b),(z,r))
    x[0,0] = torch.tensor([.8,.1,.1]).log()
    if 'release' in MODES:
        assert abs(cost(x,y,q,mask,'release'))<1e-7
    if 'agree' in MODES:
        # First row is the only teacher error. A corrected prediction is untouched.
        ref = F.kl_div(x[mask].log_softmax(1),q,reduction='batchmean')
        for mode in MODES:
            torch.testing.assert_close(cost(x,y,q,mask,mode),ref)
        x[0,0] = q[0].log()
        fixed = q.clone()
        fixed[0,:2] = .45
        for mode in MODES:
            torch.testing.assert_close(cost(x,y,q,mask,mode),F.kl_div(x[mask].log_softmax(1),fixed,reduction='batchmean'))
        x[0,0] = torch.tensor([.1,.2,.7]).log()
        torch.testing.assert_close(cost(x,y,q,mask,'agree'),F.kl_div(x[mask].log_softmax(1),q,reduction='batchmean'))
        torch.testing.assert_close(cost(x,y,q,mask,'stop'),F.kl_div(x[mask].log_softmax(1),fixed,reduction='batchmean'))
    print('Exact match, correction and finite differences passed',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if 'views' in sys.argv or (len(sys.argv)>2 and sys.argv[2] in VIEWS):
        MODES = VIEWS
    if 'hard' in sys.argv or (len(sys.argv)>2 and sys.argv[2] in HARD):
        MODES = HARD
        if sys.argv[1]=='prepare':
            from agreement import inputs
            import json
            budgets = {}
            for ds,p,y,_ in inputs():
                q = p.mean(1)
                n = int((q.argmax(1)!=y).sum())
                budgets[ds] = dict(n=n,total=len(y),alpha=.5*n/len(y))
            print(budgets,flush=True)
            strength.ROOT.joinpath('budget.json').write_text(json.dumps(budgets))
        else:
            import json
            MODES['uniform'] = json.loads((strength.ROOT/'budget.json').read_text())[sys.argv[1]]['alpha']
        if sys.argv[1]=='prepare':
            MODES['uniform'] = budgets['iemocap']['alpha']
    if 'replace' in sys.argv:
        MODES = {'replace':1.}
        if sys.argv[1]=='prepare':
            from agreement import inputs
            for ds,p,y,_ in inputs():
                avg = p.mean(1)
                wrong = avg.argmax(1)!=y
                assert int(wrong.sum())=={'iemocap':473,'f4':1262}[ds]
                assert (avg.topk(2,1).values.diff(dim=1)<0).all()
                cost.audited = False
                test = torch.randn(1,len(y),avg.size(1),requires_grad=True)
                loss = cost(test,y[None],avg,torch.ones_like(y[None],dtype=torch.bool),'replace')
                grad = torch.autograd.grad(loss,test)[0][0]*len(y)
                torch.testing.assert_close(grad[wrong],test[0,wrong].softmax(-1)-F.one_hot(y[wrong],avg.size(1)))
                torch.testing.assert_close(grad[~wrong],test[0,~wrong].softmax(-1)*avg[~wrong].sum(-1,keepdim=True)-avg[~wrong])
                print(ds,'replaced',int(wrong.sum()),'kept',int((~wrong).sum()),flush=True)
    if set(sys.argv[1:]) & {'joint','agree','stop'}:
        MODES = {'agree':.5,'stop':.5}
    strength.FACTORS = MODES
    strength.objective = objective
    if sys.argv[1:2]==['prepare']:
        check()
        strength.prepare(lambda mode,z: second.append(torch.randn_like(z,requires_grad=True)) if mode in DOUBLE else None)
        if 'hard' in sys.argv:
            for path in strength.ROOT.glob('f4_uniform_*/f4.json'):
                meta=json.loads(path.read_text())
                meta['factor']=budgets['f4']['alpha']
                path.write_text(json.dumps(meta,indent=2))
    else:
        ds,mode,s,task = sys.argv[1:]
        if mode in DOUBLE and task=='train':
            if ds=='iemocap':
                import kd
                cfg=kd.setup(ds,int(s))
                with torch.random.fork_rng(devices=[]):
                    double_forward(type(kd.train.build_model(kd.train.MixerConfig(**cfg['model']))))
            else:
                import m3
                double_forward(m3.run.O2)
        strength.fit(ds,mode,int(s),task)
