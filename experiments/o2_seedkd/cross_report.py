"""Cache training logits and report all pre-specified endpoints."""
from pathlib import Path
from statistics import mean, stdev
import sys
import torch
from sklearn.metrics import f1_score
from .cross_stage import STAGES, SEEDS, dataset, batches, model, forward, kd, json


def reload(ds,stage,seed,epoch,device):
    d=Path(f'{ds}_{stage}_{seed}')
    cfg=kd.read(d/'config.json')
    assert (cfg['dataset'],cfg['teacher_epoch'],cfg['seed'])==(ds,stage,seed)
    if stage:
        assert cfg['target_hash']==kd.digest(f'{ds}_{stage}.pt')
    net=model(ds)
    net.load_state_dict(torch.load(d/f'{epoch}.pt',map_location='cpu',weights_only=True))
    return net.to(device).eval()


@torch.inference_mode()
def prepare(ds):
    rows,sha=dataset(ds,'train')
    audit={}
    for epoch in STAGES:
        nets=[reload(ds,0,s,epoch,'cuda') for s in SEEDS]
        bank={}
        for keys,b in batches(rows,'cuda'):
            z=torch.stack([forward(net,b) for net in nets]).cpu()
            for j,k in enumerate(keys):
                bank[k]=z[:,j,:len(rows[k][-1])].clone()
        assert list(bank)==list(rows)
        path=Path(f'{ds}_logits{epoch}.pt')
        torch.save(bank,path)
        logits=torch.cat(list(bank.values()),1)
        y=torch.cat([r[-1] for r in rows.values()])
        assert logits.shape==(3,len(y),7) and torch.isfinite(logits).all()
        p=logits.softmax(-1)
        q=p.mean(0)
        torch.testing.assert_close(q.sum(-1),torch.ones(len(y)))
        targets={k:(v,label[-1]) for k,v,label in zip(rows,q.split([len(r[-1]) for r in rows.values()]),rows.values())}
        torch.save(targets,f'{ds}_{epoch}.pt')
        top=logits.topk(2,dim=-1).values
        pred=p.argmax(-1)
        entropy=torch.special.entr(q).sum(-1).mean()
        audit[epoch]=dict(logits_sha256=kd.digest(path),data_hash=sha,n=len(y),
            logit_gap=float((top[:,:,0]-top[:,:,1]).mean()),
            true_probability=float(q[torch.arange(len(y)),y].mean()),
            ensemble_acc=100*float((q.argmax(-1)==y).double().mean()),
            teacher_acc=100*float((pred==y).double().mean()),
            disagreement=100*float((pred!=pred[0]).any(0).double().mean()),
            entropy_nats=float(entropy),js_nats=float(entropy-torch.special.entr(p).sum(-1).mean()))
    Path(ds+'_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))


@torch.inference_mode()
def report(ds):
    rows,_=dataset(ds,'test')
    result={'train':kd.read(Path(ds+'_audit.json')),'evaluation':{}}
    y=torch.cat([r[-1] for r in rows.values()])
    assert len(y)==(2610 if ds=='meld' else 4201)
    for stage in (0,*STAGES):
        runs=[]
        for s in SEEDS:
            net=reload(ds,stage,s,50,'cpu')
            pred=torch.cat([forward(net,b)[b['umask']].argmax(-1) for _,b in batches(rows,'cpu')])
            runs.append(dict(seed=s,weighted_f1=f1_score(y,pred,average='weighted'),
                accuracy=float((pred==y).double().mean()),macro_f1=f1_score(y,pred,average='macro'),
                class_f1=f1_score(y,pred,average=None,zero_division=0).tolist()))
        w=[100*r['weighted_f1'] for r in runs]
        result['evaluation'][f'kd{stage}' if stage else 'teacher']=dict(
            runs=runs,mean=mean(w),sd=stdev(w),acc=100*mean(r['accuracy'] for r in runs))
        print(ds,stage,w,mean(w),stdev(w),flush=True)
    Path(ds+'_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    {'prepare':prepare,'report':report}[sys.argv[1]](sys.argv[2])
