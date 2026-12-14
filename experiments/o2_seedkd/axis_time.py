"""Replay fixed CE teacher trajectories without fitting any parameters."""
import json
from pathlib import Path
import sys
import torch
from sklearn.metrics import f1_score
from .cross_stage import SEEDS, batches, dataset, model, forward, kd

DS=sys.argv[1]
IEM=DS=='iemocap'
BASE=Path('../O2_KDStage'+('' if IEM else 'Cross')+'_20261214')
PCT=(10,20,40,60,100)


def inputs(split):
    if not IEM:
        return dataset(DS,split)[0]
    cfg=kd.setup(DS,0)
    data=kd.loader(cfg,split).dataset
    return {k:tuple(b[m] for m in ('t','a','v','qmask','labels'))
            for k,b in zip(data.dialogue_ids,data)}


def cka(a,b):
    a,b=a.double(),b.double()
    a,b=a-a.mean(0),b-b.mean(0)
    return float((a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm()))


@torch.inference_mode()
def replay(split):
    rows=inputs(split)
    y=torch.cat([r[-1] for r in rows.values()])
    valid=torch.stack([torch.cat([r[m] for r in rows.values()]).norm(dim=-1)>1e-6 for m in range(3)],1)
    reference=kd.read(BASE/('results.json' if IEM else DS+'_results.json'))
    out=dict(n=len(y),available=valid.sum(0).tolist(),runs=[])
    data=list(batches(rows,'cuda'))
    for i,s in enumerate(SEEDS):
        previous=None
        seed_rows=[]
        for pct in PCT:
            e=pct if IEM else pct//2
            if IEM:
                net=kd.train.build_model(kd.train.MixerConfig(**kd.setup(DS,s)['model']))
                path=BASE/f'teacher_{s}'/('final.pt' if e==100 else f'epoch{e}.pt')
            else:
                net=model(DS)
                path=BASE/f'{DS}_0_{s}/{e}.pt'
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            net.cuda().eval()
            features=[]
            hook=net.classifier.register_forward_pre_hook(lambda m,x:features.append(x[0]))
            scores={}
            for keep in ('tav','t','a','v','av','tv','ta'):
                preds=[]
                for _,batch in data:
                    b=dict(batch)
                    for key in 'tav':
                        if key not in keep:
                            b[key]=torch.zeros_like(b[key])
                    preds.append(forward(net,b)[b['umask']])
                logits=torch.cat(preds).cpu()
                assert torch.isfinite(logits).all()
                scores[keep]=100*f1_score(y,logits.argmax(-1),average='weighted')
                if keep=='tav':
                    hook.remove()
                    h=torch.cat([x[b['umask']] for x,(_,b) in zip(features,data)]).reshape(len(y),3,256)
                    w=net.classifier.weight.view(-1,3,256)
                    contrib=torch.einsum('nmd,kmd->nmk',h,w)
                    torch.testing.assert_close(contrib.sum(1)+net.classifier.bias,logits.cuda(),atol=1e-4,rtol=1e-4)
                    assert not h[~valid.cuda()].any()
                    a=logits.clone()
                    a[torch.arange(len(y)),y]=-torch.inf
                    rival=a.argmax(-1)
                    c=contrib.cpu()
                    margin=c[torch.arange(len(y)),:,y]-c[torch.arange(len(y)),:,rival]
                    if split=='train':
                        file=BASE/(f'logits{e}.pt' if IEM else f'{DS}_logits{e}.pt')
                        bank=torch.load(file,map_location='cpu',weights_only=True)
                        ref=torch.cat([(bank[k][0] if IEM else bank[k])[i] for k in rows])
                        torch.testing.assert_close(logits,ref,rtol=1e-4,atol=2e-4)
                    elif pct==100:
                        assert abs(scores[keep]-100*reference['evaluation']['teacher']['runs'][i]['weighted_f1'])<1e-6
            r=dict(seed=s,pct=pct,epoch=e,sha256=kd.digest(path),scores=scores,
                   drop=[scores['tav']-scores[k] for k in ('av','tv','ta')],
                   abs_logit=c.abs().mean((0,2)).tolist(),signed_margin=margin.mean(0).tolist())
            if previous is not None:
                r['cka_previous']=[cka(previous[valid[:,j],j],h[valid[:,j],j]) for j in range(3)]
            previous=h
            seed_rows.append(r)
            print(DS,split,s,pct,flush=True)
        out['runs'].append(seed_rows)
    Path(f'{DS}_{split}.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    for split in ('test','train'):
        replay(split)
