"""Frozen teacher conditional readout. No previous gold labels. Diagnostic only."""
from records import *
import itertools
import numpy as np
from sklearn.metrics import f1_score

@torch.inference_mode()
def run(ds):
    proto='dev' if ds=='f4' else 'legacy'
    train,dev,test,_=get_data(ds,proto,final=ds=='f4')
    nets=[load_teacher(ds,proto,s,train,dev)[0] for s in SEEDS]
    for s in SEEDS:
        path=M3/ds/f'kd_{s}/best.pt' if ds=='f4' else EN/ds/'T1_A1/runs'/f'{ds}_O2_seed{s}/best_test.pt'
        state=torch.load(path,map_location='cpu',weights_only=False)
        net=O2(ARCH[ds])
        net.load_state_dict(state if ds=='f4' else state['model'])
        nets.append(net.eval())
    rows=[]
    for _,batch in batches(test or dev,'cpu',ds=ds):
        probs=torch.stack([net(batch).double().softmax(-1) for net in nets],2)
        for p,y,sp,valid in zip(probs,batch['y'],batch['qmask'],batch['umask']):
            last={}
            for i in range(int(valid.sum())):
                k=int(sp[i].argmax())
                rows.append((p[last.get(k,i)],p[i],y[i],k in last))
                last[k]=i
    a,b,y,seen=[torch.stack(v) if j<3 else torch.tensor(v) for j,v in enumerate(zip(*rows))]
    r=a[:,:3].mean(1)
    q=b[:,:3].mean(1)
    def score(z):
        assert z.min()>=0 and torch.isfinite(z).all()
        torch.testing.assert_close(z.sum(1),torch.ones_like(y,dtype=z.dtype))
        return np.array([100*f1_score(y,z.argmax(1),average='weighted'),-z[torch.arange(len(y)),y].log().mean().item()])
    print(ds,len(y),int(seen.sum()),'mean',score(q),'student',[round(score(b[:,s])[0],4) for s in (3,4,5)])
    for perm in itertools.permutations(range(3)):
        joint=a[:,list(perm)].transpose(1,2)@b[:,:3]/3
        cond=joint/r[:,:,None]
        def apply(prior):
            z=(cond*prior[:,:,None]).sum(1)
            return torch.where(seen[:,None],z,q)
        torch.testing.assert_close(apply(r),q)
        for label,priors in [('hard',[torch.nn.functional.one_hot(r.argmax(1),q.size(1))]),('soft',[a[:,s] for s in (3,4,5)])]:
            vs=[apply(v) for v in priors]
            delta=np.stack([score(z)-score(q) for z in vs])
            print(''.join(map(str,perm)),label,'delta',*np.round(delta.mean(0),6),'wf1_by_prior',*np.round(delta[:,0],5),'changes',*[int((z.argmax(1)!=q.argmax(1)).sum()) for z in vs])
torch.set_num_threads(3)
for ds in ('iemocap','meld','f4'):run(ds)
