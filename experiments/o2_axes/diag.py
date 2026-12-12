"""Four diagnostics; all fitted bases and screening signals use train data."""
import os
import subprocess
import json
from pathlib import Path
from itertools import combinations,product
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from replay import (sha,base,MixerConfig,build_model,DataLoader,CSSDialogueDataset,
                    collate_dialogues,validate_biggpu_devices)

stages=['input','M1','L1','D1','M2','L2','D2']
variants=[''.join(v) for v in product('ZH',repeat=3) if 'H' in v]
pairs=list(combinations(range(3),2))


def read(p):
    return json.loads(p.read_text())


def sv(x, full=False):
    x=x.double()
    mu=x.mean(0)
    gram=(x-mu).T@(x-mu)
    w,u=torch.linalg.eigh(gram)
    p=w.flip(0).clamp_min(0)
    p=p/p.sum()
    e=p.cumsum(0)
    stats=dict(erank=float((-(p*p.clamp_min(1e-20).log()).sum()).exp()))
    if full:
        stats.update({f'e{k}':float(e[k-1]) for k in [8,16,32,64,128]})
        stats.update({f'r{k}':int((e<k/100).sum())+1 for k in [90,95,99]})
    return stats,(mu.float(),u.flip(1).float())


def compare(model):
    a,b=model.blocks
    def flat(m):
        return torch.cat([p.flatten() for p in m.parameters()])
    def sim(x,y):
        return float(F.cosine_similarity(x.flatten(),y.flatten(),0))
    row={key:sim(x,y) for key,x,y in zip('QKV',a.temporal.qkv.weight.chunk(3),b.temporal.qkv.weight.chunk(3))}
    row.update(ffn=sim(flat(a.ffn),flat(b.ffn)),M=sim(a.modality.mixer.weight,b.modality.mixer.weight))
    return row


def attention(z,avail):
    # Both query and history keys must exist for each pair. Exclude singleton supports.
    b,l,_=avail.shape
    ix=torch.arange(l,device=z.device)
    dist=(ix[:,None]-ix[None,:]).abs()
    z=z.view(b,3,8,l,l)
    rows=[]
    for i,j in pairs:
        mask=avail[:,:,i]&avail[:,:,j]
        common=mask[:,None,:,None]&mask[:,None,None,:]
        x=z[:,i]*common
        y=z[:,j]*common
        valid=((x>0)&(y>0)).sum(-1)>=2
        sim=F.cosine_similarity(x,y,dim=-1)
        def avg_distance(v):
            return (v*dist).sum(-1)/v.sum(-1).clamp_min(1e-12)
        rows.append(torch.stack([valid.sum((0,2)),(sim*valid).sum((0,2)),
                                 (avg_distance(x)*valid).sum((0,2)),(avg_distance(y)*valid).sum((0,2))],-1))
    return torch.stack(rows).double()


@torch.no_grad()
def run(ds,seed,cache):
    root=base/'runs'/f'{ds}_O2_seed{seed}'
    cfg=read(root/'config.json')
    assert sha(root/'best_test.pt')==read(root/'verification.json')['checkpoint_sha256']
    for fn,digest in cfg['source_sha256'].items():
        assert sha(base/'code/dialogue_mixer'/fn)==digest
    c=MixerConfig(**cfg['model'])
    assert c.block_order=='O2' and c.layers==2 and c.causal
    m=build_model(c).cuda().eval()
    m.load_state_dict(torch.load(root/'best_test.pt',map_location='cpu')['model'],strict=True)
    mods=[m.blocks[0]]
    for b in m.blocks:
        mods.extend([b.modality,b.temporal,b])
    result=dict(ds=ds,seed=seed,checkpoint=sha(root/'best_test.pt'),data=cfg['pickle_sha256'],
                config=sha(root/'config.json'),params=compare(m))
    for split in ['train','test']:
        ids=cfg[split+'_dialogue_ids']
        key=(ds,split,tuple(ids),cfg['pickle_sha256'])
        if key not in cache:
            assert sha(cfg['training']['pickle'])==key[-1]
            cache[key]=CSSDialogueDataset(cfg['training']['pickle'],ds,split,dialogue_ids=ids)
        batches=[]
        chunks=[]
        att=[]
        labels=[]
        ref=[]
        for raw in DataLoader(cache[key],batch_size=32,collate_fn=collate_dialogues):
            batch={k:raw[k].cuda() for k in ('t','a','v','qmask','umask','labels')}
            batches.append(batch)
            valid=batch['umask']
            labels.extend(batch['labels'][valid].tolist())
            hs=[]
            probs=[]
            handles=[mods[0].register_forward_pre_hook(lambda _,args: hs.append(args[0]))]
            for mod in mods[1:]:
                handles.append(mod.register_forward_hook(lambda _,args,v: hs.append(v if torch.is_tensor(v) else v[0])))
            for b in m.blocks:
                handles.append(b.temporal.attention_dropout.register_forward_pre_hook(lambda _,args: probs.append(args[0])))
            out=m(batch)
            for hook in handles:
                hook.remove()
            assert len(hs)==7 and torch.equal(hs[-1],out['hidden']) and len(probs)==4
            av=out['available']
            att.append(torch.stack([attention(p,av) for p in probs]))
            chunks.append((torch.stack([h[valid] for h in hs]),av[valid]))
            ref.extend(out['logits'][valid].argmax(1).tolist())
        if split=='test':
            saved=read(root/'best_test_predictions.json')
            assert ref==saved['predictions'] and labels==saved['labels']
        feats=torch.cat([x for x,a in chunks],1)
        av=torch.cat([a for x,a in chunks])
        stats={}
        if split=='train':
            bases={}
            for name,h in zip(stages,feats):
                info,bases[name]=sv(h[av],True)
                info['per_slot']=[sv(h[av[:,i],i])[0]['erank'] for i in range(3)]
                stats[name]=info
            result['spectra']=stats
        x,y=[feats[i][av].double() for i in (3,6)]
        x=x-x.mean(0)
        y=y-y.mean(0)
        cka=float((x.T@y).square().sum()/((x.T@x).norm()*(y.T@y).norm()))
        att=torch.stack(att).sum(0)
        assert att[...,0].min()>0
        att[...,1:]/=att[...,:1]
        def score(p):
            return float(f1_score(labels,p,average='weighted')*100)
        def evaluate():
            preds=[]
            for data in batches:
                z=m(data)['logits'][data['umask']]
                assert z.isfinite().all()
                preds.append(z.argmax(1))
            return score(torch.cat(preds).tolist())
        scores={'O2':score(ref)}
        for loc in ['1','2','12']:
            for mode in variants:
                handles=[]
                for layer in loc:
                    b=m.blocks[int(layer)-1]
                    def start(_,args):
                        h,a=args[:2]
                        t=_.temporal
                        z=(t.norm(h)*a.unsqueeze(-1)).transpose(1,2).reshape(-1,h.size(1),h.size(-1))
                        t.qkv.pre=F.linear(z,t.qkv.weight)
                    def swap(mod,args,v):
                        return torch.cat([h if tag=='H' else z for tag,h,z in zip(mode,mod.pre.chunk(3,-1),v.chunk(3,-1))],-1)
                    handles.extend([b.register_forward_pre_hook(start),b.temporal.qkv.register_forward_hook(swap)])
                scores[loc+'_'+mode]=evaluate()
                for hook in handles:
                    hook.remove()
        for name,mod in zip(stages,mods):
            mu,u=bases[name]
            for rank in [8,16,32,64,128]:
                def compress(h,a):
                    q=u[:,:rank]
                    return (((h-mu)@q)@q.T+mu)*a.unsqueeze(-1)
                def pre(_,args):
                    return (compress(args[0],args[1]),*args[1:])
                def post(_,args,v):
                    if torch.is_tensor(v):
                        return compress(v,args[1])
                    return (compress(v[0],args[1]),*v[1:])
                hook=mod.register_forward_pre_hook(pre) if name=='input' else mod.register_forward_hook(post)
                scores[name+'_'+str(rank)]=evaluate()
                hook.remove()
        orig=m.blocks[1]
        m.blocks[1]=m.blocks[0]
        scores['shared']=evaluate()
        m.blocks[1]=orig
        assert evaluate()==scores['O2']
        result[split]=dict(scores=scores,att=att.tolist(),cka=cka)
        print(ds,seed,split,scores['O2'],flush=True)
    return result


if __name__=='__main__':
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu,subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    cache={}
    audit=dict(server='biggpu',gpu=gpu,torch=torch.__version__,script=sha(Path(__file__)),rules=sha(Path('rules.json')),runs=[])
    for ds in ('iemocap','meld'):
        for seed in (0,1,42):
            audit['runs'].append(run(ds,seed,cache))
            Path('diag.json').write_text(json.dumps(audit,indent=1)+'\n')
