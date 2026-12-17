"""Off-diagonal Pearson covariance via inner products of low rank factors."""
import torch,csv
torch.set_num_threads(2)
def corr(cov):
    sd=cov.diag().sqrt()
    return (cov/sd[:,None]/sd[None,:])[[0,0,1],[1,2,2]].tolist()
with open('global_train.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('ds n raw01 raw042 raw142 partial01 partial042 partial142'.split())
    for ds in ['iemocap','meld','f4']:
        h,p=torch.load(ds+'_train.pt',weights_only=True)
        xs=[x.double() for x in [*h,*p]]
        n=len(h[0])
        sums=torch.stack([x.sum(0).square().sum()-x.square().sum() for x in xs])
        gram=torch.stack([torch.stack([(x.T@y).square().sum()-(x.square().sum(1)*y.square().sum(1)).sum() for x in xs]) for y in xs])
        c=gram-sums.outer(sums)/(n*(n-1))
        r=c[:3,:3]-c[:3,3:]@torch.linalg.solve(c[3:,3:],c[3:,:3])
        w.writerow([ds,n*(n-1)//2,*corr(c[:3,:3]),*corr(r)])
