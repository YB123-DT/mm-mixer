from train import *
torch.manual_seed(0)
for mode in ('G1','G2','G3','G4'):
    h=nn.Parameter(torch.randn(2,4,768,device='cuda'))
    y=torch.tensor([[0,0,1,-1],[2,2,-1,-1]],device='cuda')
    mask=y>=0
    head=nn.Linear(768,7).cuda()
    q=torch.randn(5,7,device='cuda').softmax(1)
    obj=Objective(mode,7,0).cuda()
    params=[h,*head.parameters(),*obj.parameters()]
    old=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW(params,weight_decay=0.)
    trace=[]
    def closure():
        trace.append((h.detach().clone(),torch.rand(2,device='cuda')))
        return obj(h[mask],head(h)[mask],y[mask],q,head)
    loss=step(closure,opt,params,mode=='G3')
    assert torch.isfinite(loss) and not h.grad[~mask].any()
    assert all(p.grad.isfinite().all() and not torch.equal(p,o) for p,o in zip(params,old))
    if mode=='G3':
        assert torch.equal(trace[0][1],trace[1][1]) and 0<(trace[0][0]-trace[1][0]).norm()<=.0501
    if mode=='G4':
        gen=np.random.default_rng(100)
        idx=gen.permutation(5)
        a=q.new_tensor(gen.beta(.2,.2,(5,1)))
        z=F.linear(old[0][mask],old[1],old[2])
        torch.testing.assert_close(loss,F.kl_div((a*z+(1-a)*z[idx]).log_softmax(1),a*q+(1-a)*q[idx],reduction='batchmean'))
    print(mode,'passed')
assert supcon(torch.eye(3),torch.arange(3))==0
