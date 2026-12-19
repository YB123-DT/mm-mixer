"""Match changes to the gated temporal output per query, slot and block."""
import csv
import sys
import torch
from sklearn.metrics import f1_score
from records import SEEDS, batches, get_data, load_teacher
from value_hooks import install

@torch.inference_mode()
def run(ds):
    train,test,_,_=get_data(ds,'legacy')
    for seed in SEEDS:
        net,_=load_teacher(ds,'legacy',seed,train,test)
        handles=[hook for block in net.blocks for hook in install(block)]
        modes=('DD','ZD','DZ','ZZ','cur','past')
        logits={m:[] for m in modes}
        ys=[]
        stats=[]
        for _,b in batches(test,'cpu',ds=ds):
            h,mask,valid=net.project(b)
            ys.append(b['y'][valid])
            for mode in modes:
                state=h
                for layer,block in enumerate(net.blocks):
                    t=block.temporal
                    sp=b['qmask'].to(h.dtype)
                    if mode not in ('cur','past'):
                        t.mode=mode
                        state=block(state,mask,sp)
                        continue
                    # Run block pre-hook on the actual incoming state.
                    t.mode='DD'
                    block(state,mask,sp)
                    z=block.modality(state,mask)
                    def temporal(m):
                        t.mode=m
                        t.call=0
                        return t(z,mask,sp)
                    base=temporal('DD')
                    c=temporal('ZD')-base
                    p=temporal('DZ')-base
                    cn,pn=[v.norm(dim=-1,keepdim=True) for v in (c,p)]
                    budget=torch.minimum(cn,pn)
                    budget[budget<1e-6]=0
                    dc=c*(budget/cn.clamp_min(1e-8))
                    dp=p*(budget/pn.clamp_min(1e-8))
                    torch.testing.assert_close(dc.norm(dim=-1),dp.norm(dim=-1),atol=1e-6,rtol=1e-5)
                    assert not dp[:,0].any()
                    if mode=='cur' and layer==0:
                        stats.append(torch.cat([cn,pn,budget],-1)[mask])
                    u=base+(dc if mode=='cur' else dp)
                    state=(u+block.ffn(block.norm(u)))*mask[...,None]
                logits[mode].append(net.classifier(state.flatten(2))[valid])
        for hook in handles:hook.remove()
        y=torch.cat(ys)
        results=[ds,seed]
        for m in modes:
            v=torch.cat(logits[m])
            results.extend([100*f1_score(y,v.argmax(-1),average='weighted'),torch.nn.functional.cross_entropy(v.double(),y).item()])
        s=torch.cat(stats)
        w.writerow(results+s.mean(0).tolist()+[(s[:,2]>0).float().mean().item()])
        sys.stdout.flush()
torch.set_num_threads(3)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('dataset seed DD nllDD ZD nllZD DZ nllDZ ZZ nllZZ cur nllcur past nllpast normC normP budget active'.split())
for ds in ('iemocap','meld'):run(ds)
