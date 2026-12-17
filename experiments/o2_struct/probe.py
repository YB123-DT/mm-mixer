import sys,torch,json,itertools,csv
from pathlib import Path
from experiments.o2_seedkd.views import inputs,ROOT,wf
import torch.nn.functional as F
torch.set_num_threads(1)
ds=sys.argv[1]
def batches(split):
    if ds!='f4':
        import kd
        return list(kd.loader(kd.setup(ds,0),'train'))
    from experiments.o2_m3ed.run import load,batches
    cfg=json.loads((ROOT.parent/'O2_M3ED_20261213/f4/config.json').read_text())
    root=Path('/data2/yb/datasets/M3ED/official')
    return [dict(b,labels=b['y']) for _,b in batches(load(root,root/cfg['pickle'])[split],'cpu')]

def capture(net,b):
    a=[];g=[];h=[];hooks=[]
    for m in net.modules():
        if hasattr(m,'raw_decay') and hasattr(m,'gate'):
            hooks.append(m.attention_dropout.register_forward_pre_hook(lambda _,x:a.append(x[0].mean(1))))
            hooks.append(m.gate.register_forward_hook(lambda _,x,z:g.append(z.sigmoid().squeeze(-1))))
    hooks.append(net.classifier.register_forward_pre_hook(lambda _,x:h.append(x[0])))
    z=net(b)
    for hook in hooks:hook.remove()
    p=(z['logits'] if isinstance(z,dict) else z).softmax(-1)
    assert len(a)==4 and len(g)==2 and h[0].size(-1)==768
    return p,F.normalize(h[0],dim=-1),torch.stack(a),torch.stack(g)

def report(key,parts):
    x=torch.cat(parts).double()
    y=x[:,:3]
    cov=torch.corrcoef(y.T)
    c=x[:,3:]
    c=torch.cat([torch.ones_like(y[:,:1]),c],1)
    res=y-c@torch.linalg.lstsq(c,y,driver='gelsd').solution
    r=torch.corrcoef(res.T)
    ix=torch.triu_indices(3,3,1).unbind()
    return [key,len(y),*cov[ix].tolist(),cov[ix].mean().item(),*r[ix].tolist(),r[ix].mean().item(),(res.var(0)/y.var(0)).mean().item()]

@torch.no_grad()
def run():
    nets,sets={},{}
    for j,(net,test,ref,path) in enumerate(itertools.islice(inputs(ds),3)):
        nets[j]=net
        if not sets:
            sets['test']=test
            if ds=='f4':sets['dev']=batches('val')
            sets['train']=batches('train')
    for split,data in sets.items():
        from collections import defaultdict
        bank=defaultdict(list)
        hs=[];ps=[]
        for b in data:
            p,h,a,g=[torch.stack(v) for v in zip(*(capture(m,b) for m in nets.values()))]
            valid=b['umask'].bool()
            hs.append(h[:,valid]);ps.append(p[:,valid])
            L=valid.shape[1]
            pos=torch.arange(L)
            lag=pos[:,None]-pos
            mask=valid[:,:,None]&valid[:,None,:]&(lag>0)
            same=(b['qmask'].float()@b['qmask'].float().transpose(-1,-2)>.5)
            sim=p@p.transpose(-1,-2)
            y=(h@h.transpose(-1,-2))[:,mask].T
            prob=sim[:,mask].T
            bank['geometry'].append(torch.cat([y,prob],1))
            bank['geometry_extra'].append(torch.cat([y,prob,same[mask][:,None],lag.expand_as(mask)[mask].float().log()[:,None]],1))
            for layer in range(2):
                both=(a[0,2*layer].sum(-1)>0)&(a[0,2*layer+1].sum(-1)>0)
                counts=[(a[0,2*layer+k]>0).sum(-1) for k in range(2)]
                mod=torch.arange(len(both)).remainder(3)[:,None].expand_as(both)
                bank['gate'+str(layer)].append(torch.cat([g[:,layer][:,both].T,*[v[both].float().log()[:,None] for v in counts],F.one_hot(mod[both],3).float()],1))
                for k in range(2):
                    att=a[:,2*layer+k]
                    ok=att[0]>0
                    assert ((att>0)==ok).all()
                    ok=ok&(counts[k]>=2)[...,None]
                    d=lag.expand_as(ok)[ok]
                    n=counts[k][...,None].expand_as(ok)[ok].float()
                    u=att[:,ok].T
                    ctl=torch.stack([1/n,d.float().log1p(),(d==0).float(),1/(1+d),1/n**2],1)
                    bank['SO'[k]+str(layer)].append(torch.cat([u,ctl],1))
                    # subtract row uniform and regress distance-only attention using trained decay
                    bases=[]
                    for net in nets.values():
                        module=[m for m in net.modules() if hasattr(m,"raw_decay") and hasattr(m,"gate")][layer]
                        decay=F.softplus(module.raw_decay[:,k]).repeat(len(valid),1)
                        base=(-decay[:,:,None,None]*lag).masked_fill(~(att[0]>0)[:,None],-1e9).softmax(-1).mean(1)
                        bases.append(base[ok][:,None])
                    bank['SO'[k]+str(layer)+'_lag'].append(torch.cat([u,ctl,*bases],1))
        H,P=torch.cat(hs,1),torch.cat(ps,1)
        if split=='train':torch.save((H,P),ROOT/(ds+'_train.pt'))
        for name,parts in bank.items():
            row=report(name,parts)
            print(ds,split,name,row[1],round(row[5],3),round(row[9],3),flush=True)
            writer.writerow([ds,split,*row])
with open(ds+'.csv','w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('ds split metric n raw01 raw042 raw142 raw res01 res042 res142 residual variance'.split())
    run()
