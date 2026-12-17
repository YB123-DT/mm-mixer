from pathlib import Path
import torch,json,csv,numpy as np
def load(path):return torch.load(path,weights_only=False,map_location='cpu')
def read(path):return json.loads(path.read_text())
d=Path('..')
base=d/'O2_KDHigh_20261213/iemocap/T1_A1'
sh=d/'O2_HistFact_1217_shuffle'
def bank(p):return torch.cat([v[0] for v in load(p/'iemocap.pt').values()])
def tv(p,q):return (p-q).abs().sum(-1)*.5
def entropy(p):return -torch.special.xlogy(p,p).sum(-1)
def js(p,q):return entropy((p+q)/2)-(entropy(p)+entropy(q))/2
for split,(f,_,y,first) in load(d/'O2_ContextRival_1217/diag.pt').items():
    b,moved=load(split+'.pt')
    p,q=f.mean(0),b.mean(0)
    if split=='train':
        torch.testing.assert_close(p,bank(base),atol=2e-6,rtol=1e-5)
        p=bank(base)
    mask=1-torch.nn.functional.one_hot(y,6)
    def rival(x):
        z=x.double()*mask
        return z/z.sum(1,keepdim=True)
    r,s=rival(p),rival(q)
    a=p.gather(1,y[:,None])
    target=((1-a)*s).float().scatter(1,y[:,None],a)
    if split=='train':
        print('max target drift',float((target-bank(sh)).abs().max()))
        torch.testing.assert_close(target,bank(sh),atol=2e-6,rtol=1e-5)
        target=bank(sh)
        assert torch.equal(target.gather(1,y[:,None]),a)
    p,q,target=[x.double() for x in (p,q,target)]
    rf=r.argmax(1)!=s.argmax(1)
    metrics=dict(topflip=p.argmax(1)!=q.argmax(1),rivalflip=rf,targetflip=p.argmax(1)!=target.argmax(1),raw_tv=tv(p,q),rival_tv=tv(r,s),target_tv=tv(p,target),raw_js=js(p,q),target_js=js(p,target),full_y=a.flatten(),shuffle_y=q.gather(1,y[:,None]).flatten(),full_H=entropy(p),target_H=entropy(target))
    print(split)
    for name,idx in [('all',~first),('moved',moved),('flip',rf&~first),('same',~rf&~first)]:
        print(name,int(idx.sum()),{k:round(float(v[idx].double().mean()),6) for k,v in metrics.items()})
    for k in ('raw_tv','target_tv'):
        v=metrics[k][~first]
        print(k,np.percentile(v,[25,50,75,90,95,99]),[int((v<t).sum()) for t in [.001,.01,.05]],int((v>=.10).sum()))
    print('share of TV',float(metrics['target_tv'][rf].sum()/metrics['target_tv'].sum()))
    columns=['happy','sad','neutral','angry','excited','frustrated']
    with open(split+'_private.csv','w') as file:
        w=csv.writer(file,lineterminator='\n')
        w.writerow(['dialogue','turn','label','moved']+[prefix+'_'+k for prefix in ['full','shuffle','controlled'] for k in columns]+list(metrics))
        for i in range(len(y)):
            if first[i]:t=0
            t+=1
            w.writerow([int(first[:i+1].sum()),t,columns[y[i]],int(moved[i]),*p[i].tolist(),*q[i].tolist(),*target[i].tolist(),*[float(v[i]) for v in metrics.values()]])
for seed in (0,1,42):
    pair=[folder/'runs'/f'iemocap_O2_seed{seed}' for folder in [base,sh/str(seed)]]
    u,v=[np.array(read(x/'best_test_predictions.json')['predictions']) for x in pair]
    gt=y.numpy()
    curves=np.array([[r['weighted_f1']*100 for r in read(x/'history.json')] for x in pair])
    print(seed,'changed/fix/harm',sum(u!=v),sum((u!=gt)&(v==gt)),sum((v!=gt)&(u==gt)),'delta at full peak',np.diff(curves[:,curves[0].argmax()]))
