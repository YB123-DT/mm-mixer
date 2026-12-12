"""Frozen O2 diagnostics. VJP by readout slot and train-fit ridge reconstruction."""
import json
import os
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from replay import (base, sha, CSSDialogueDataset, DataLoader, collate_dialogues,
                    MixerConfig, build_model, validate_biggpu_devices)


def read(p):
    return json.loads(p.read_text())


def gradients(model, out, y, valid):
    groups = {}
    for i,b in enumerate(model.blocks,1):
        for name,mod in [('M',b.modality.value),('L',b.temporal),('D',b.ffn)]:
            groups[f'{name}{i}']=[p for n,p in mod.named_parameters() if n!='raw_decay']
    params=sum(groups.values(),[])
    loss=F.cross_entropy(out['logits'][valid], y)
    g=torch.autograd.grad(loss,out['hidden'],retain_graph=True)[0]
    def vjp(v):
        return torch.autograd.grad(out['hidden'],params,v,retain_graph=True)
    parts=[vjp(g*mask[:,None]) for mask in torch.eye(3,device=g.device)]
    full=torch.autograd.grad(loss,params)
    result={}
    pos=0
    for name,ps in groups.items():
        end=pos+len(ps)
        def vec(xs):
            return torch.cat([x.flatten() for x in xs[pos:end]])
        u=torch.stack([vec(p) for p in parts])
        ref=vec(full)
        err=(u.sum(0)-ref).norm()/ref.norm().clamp_min(1e-12)
        result[name]=(u@u.T,err)
        pos=end
    row={}
    for name,(mat,err) in result.items():
        assert err<1e-4 and torch.isfinite(mat).all()
        row[name]=dict(gram=mat.tolist(),relative_error=err.item())
    return row


@torch.no_grad()
def reconstruction(model, train, test):
    h,_,a=train
    x,y,b=test
    w=model.classifier.weight.double()
    bias=model.classifier.bias.double()
    def score(t):
        z=F.linear(t.flatten(1),w,bias)
        pred=z.argmax(1)
        return dict(wf1=100*f1_score(y.cpu(),pred.cpu(),average='weighted'),
                    ce=F.cross_entropy(z,y).item(),correct=pred.eq(y).sum().item())
    ret={'full':score(x)}
    for i,key in enumerate('TAV'):
        peers=[j for j in range(3) if j!=i]
        def design(t,avail):
            return torch.cat((t[:,peers].flatten(1),avail[:,peers].double()),1)
        fit=a[:,i]
        use=b[:,i]
        inputs=design(h,a)[fit]
        targets=h[fit,i]
        mu=inputs.mean(0)
        avg=targets.mean(0)
        centered=inputs-mu
        gram=centered.T@centered
        regularizer=0.01*gram.diag().mean()
        coef=torch.linalg.solve(gram+regularizer*torch.eye(len(gram),device=x.device,dtype=x.dtype),
                                centered.T@(targets-avg))
        estimate=(design(x,b)[use]-mu)@coef+avg
        z=x.clone()
        z[:,i]=0
        record={'zero':score(z),'present':int(use.sum())}
        z[use,i]=avg
        record['mean']=score(z)
        z[use,i]=estimate
        record['ridge']=score(z)
        record['r2']=1-((estimate-x[use,i]).square().sum()/(x[use,i]-avg).square().sum()).item()
        ret[key]=record
    return ret


def run(ds,seed,cache):
    path=base/'runs'/f'{ds}_O2_seed{seed}'
    cfg=read(path/'config.json')
    ck=path/'best_test.pt'
    assert sha(ck)==read(path/'verification.json')['checkpoint_sha256']
    for fn,digest in cfg['source_sha256'].items():
        assert sha(base/'code/dialogue_mixer'/fn)==digest
    c=MixerConfig(**cfg['model'])
    assert c.block_order=='O2' and c.classifier_head=='linear' and c.fusion_mode=='concat'
    model=build_model(c).cuda().eval()
    model.load_state_dict(torch.load(ck,map_location='cpu')['model'],strict=True)
    grads=[]
    sets=[]
    for split in ['train','test']:
        data=cfg['training']['pickle']
        ids=cfg[split+'_dialogue_ids']
        k=(ds,split,tuple(ids),cfg['pickle_sha256'])
        if k not in cache:
            assert sha(data)==k[-1]
            cache[k]=CSSDialogueDataset(data,ds,split,dialogue_ids=ids)
        loader=DataLoader(cache[k],batch_size=32,shuffle=split=='train',collate_fn=collate_dialogues,
                          generator=torch.Generator().manual_seed(2025))
        hs,ys,avail,preds=[],[],[],[]
        for raw in loader:
            batch={key:raw[key].cuda() for key in ('t','a','v','qmask','umask','labels')}
            valid=batch['umask']
            y=batch['labels'][valid]
            out=model(batch)
            if split=='train':
                grads.append(gradients(model,out,y,valid))
            hs.append(out['hidden'][valid].detach().double())
            ys.append(y)
            avail.append(out['available'][valid])
            preds.extend(out['logits'][valid].argmax(1).tolist())
        sets.append(tuple(map(torch.cat,(hs,ys,avail))))
    saved=read(path/'best_test_predictions.json')
    assert preds==saved['predictions'] and sets[1][1].tolist()==saved['labels']
    views=reconstruction(model,*sets)
    assert abs(views['full']['wf1']-100*saved['weighted_f1'])<1e-7
    print(ds,seed,views['full'],flush=True)
    return dict(ds=ds,seed=seed,model=sha(ck),config=sha(path/'config.json'),data=cfg['pickle_sha256'],
                views=views,grads=grads)


if __name__=='__main__':
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu,subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    audit=dict(gpu=gpu,server='biggpu',torch=torch.__version__,source=(base/'source_commit.txt').read_text().strip(),
               script=sha(Path(__file__)),replay=sha(Path('replay.py')),runs=[])
    cache={}
    for ds in ['iemocap','meld']:
        for seed in (0,1,42):
            audit['runs'].append(run(ds,seed,cache))
            Path('gradview.json').write_text(json.dumps(audit,indent=1)+'\n')
