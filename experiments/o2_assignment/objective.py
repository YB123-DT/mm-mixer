import torch
import torch.nn.functional as F

def edges(batch):
    valid=batch['umask']
    ids=batch['qmask'].argmax(-1)
    t=torch.arange(ids.shape[1],device=ids.device)
    eligible=(ids[:,:,None]==ids[:,None,:]) & valid[:,None,:] & (t[None,:]<t[:,None])
    prev=torch.where(eligible,t,-1).amax(-1)
    loc=valid.long().flatten().cumsum(0).view_as(valid)-1
    take=valid & (prev>=0)
    i=loc[take]
    j=loc.gather(1,prev.clamp_min(0))[take]
    y=batch['labels'][valid]
    use=y[i]!=y[j]
    return i[use],j[use]

def permute(y,i,j):
    # Cyclic permutation in each ordered label pair, no training RNG.
    key=y[i]*100+y[j]
    order=key.argsort(stable=True)
    _,counts=key[order].unique_consecutive(return_counts=True)
    ends=counts.cumsum(0)
    idx=torch.arange(len(j),device=y.device)
    nxt=idx+1
    nxt[ends-1]=ends-counts
    result=j.clone()
    result[order]=j[order[nxt]]
    return result

def objective(z,y,arm,b):
    ce=sum(F.cross_entropy(v,y) for v in z)
    i,j=edges(b)
    if arm==2:
        j=permute(y,i,j)
    if not len(i):
        return ce
    a,c=y[i],y[j]
    delta=z[:,i,a]-z[:,i,c]+z[:,j,c]-z[:,j,a]
    return ce+.1*F.softplus(-delta).mean(1).sum()

if __name__=='__main__':
    y=torch.tensor([0,1,2,1,0,2])
    batch=dict(qmask=F.one_hot(torch.tensor([[0,1,0,1],[0,0,0,0]])),umask=torch.tensor([[1,1,1,1],[1,1,0,0]]).bool(),labels=torch.tensor([[0,1,2,1],[0,2,-1,-1]]))
    i,j=edges(batch)
    assert i.tolist()==[2,5] and j.tolist()==[0,4]
    assert permute(y,i,j).tolist()==[4,0]
    for arm in [1,2]:
        z=torch.zeros(3,6,3,requires_grad=True)
        loss=objective(z,y,arm,batch)
        loss.backward()
        assert torch.isfinite(z.grad).all() and (z.grad[:,i,2]<0).all()
        assert objective(z-.01*z.grad,y,arm,batch)<loss
    print('passed')
