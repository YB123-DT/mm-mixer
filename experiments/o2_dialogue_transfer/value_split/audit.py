"""Separate diagonal from strictly earlier Value messages, in both O2 blocks."""
import csv,sys
import torch
from sklearn.metrics import f1_score
from records import SEEDS, get_data, load_teacher, batches

def install(block):
    t=block.temporal
    def save(_,args):
        h,mask,_=args
        mod=block.modality
        # D retains the learned self-channel update but removes all off-diagonal edges.
        hdiag=h+mod.mixer.weight.diag()[None,None,:,None]*mod.value(mod.norm(h))
        def values(src):
            z=(t.norm(src)*mask[...,None]).transpose(1,2).flatten(0,1)
            return torch.nn.functional.linear(z,t.qkv.weight.chunk(3)[2])
        t.cache={'H':values(h),'D':values(hdiag)}
        t.call=0
    def choose(_,args,out):
        q,k,v=out.chunk(3,-1)
        t.cache['Z']=v
        t.diff=t.cache[t.mode[0]]-t.cache[t.mode[1]]
        return torch.cat([q,k,t.cache[t.mode[1]]],-1)
    def attention(_,args,a):
        if t.call==0:
            t.diag=a.diagonal(dim1=-2,dim2=-1).transpose(1,2)
        else:
            assert not a.diagonal(dim1=-2,dim2=-1).any()
        t.call+=1
    def replace(_,args):
        v=args[0]
        delta=(t.diag[...,None]*t.diff.unflatten(-1,(8,-1))).flatten(-2)
        return (v+delta,)
    return [block.register_forward_pre_hook(save),t.qkv.register_forward_hook(choose),
            t.attention_dropout.register_forward_hook(attention),t.output_intra.register_forward_pre_hook(replace)]

@torch.inference_mode()
def run(ds,writer):
    train,test,_,_=get_data(ds,'legacy')
    for seed in SEEDS:
        net,_=load_teacher(ds,'legacy',seed,train,test)
        modes=['HH','ZH','HZ','ZZ','DD','ZD','DZ']
        ys=[];pred={m:[] for m in modes}
        handles=[]
        for _,b in batches(test,'cpu',ds=ds):
            valid=b['umask'].bool()
            ys.append(b['y'][valid])
            if not handles:
                ref=net(b)
                handles=[hook for block in net.blocks for hook in install(block)]
            out={}
            for m in modes:
                for block in net.blocks:block.temporal.mode=m
                out[m]=net(b)
                pred[m].append(out[m][valid].argmax(-1))
            if len(ys)==1:torch.testing.assert_close(ref,out['ZZ'])
            for l,r in [('HH','HZ'),('ZZ','ZH'),('DD','DZ'),('ZZ','ZD')]:
                torch.testing.assert_close(out[l][:,0],out[r][:,0],atol=1e-5,rtol=1e-5)
        for hook in handles:hook.remove()
        y=torch.cat(ys)
        writer.writerow([ds,seed,len(y)]+[100*f1_score(y,torch.cat(pred[m]),average='weighted') for m in modes])
        sys.stdout.flush()

torch.set_num_threads(3)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('dataset seed n HH ZH HZ ZZ DD ZD DZ'.split())
for ds in ['iemocap','meld']:run(ds,w)
