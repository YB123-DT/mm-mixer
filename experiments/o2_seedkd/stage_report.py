"""Training-only teacher diagnostics, then final held-out evaluation of all fixed runs."""
from pathlib import Path
import json
import sys
from statistics import mean,stdev
import torch
from .folds import tr,kd,cfg,ids,seeds,stages,build,restore


@torch.inference_mode()
def prepare():
    audit={}
    for epoch in stages:
        models=[]
        for seed in seeds:
            d=Path(f'teacher_{seed}')
            assert kd.read(d/'config.json')['train_ids']==ids
            net=build()
            path=d/('final.pt' if epoch==100 else f'epoch{epoch}.pt')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            models.append(net.eval())
        bank={}
        for batch in kd.loader(cfg,'train'):
            z=torch.stack([model(batch)['logits'] for model in models])
            for j,k in enumerate(batch['dialogue_ids']):
                valid=batch['umask'][j].bool()
                bank[k]=(z[:,j,valid].clone(),batch['labels'][j,valid].clone())
        assert list(bank)==ids
        torch.save(bank,f'logits{epoch}.pt')
        logits=torch.cat([v[0] for v in bank.values()],1)
        y=torch.cat([v[1] for v in bank.values()])
        assert logits.shape==(3,5810,6) and torch.isfinite(logits).all()
        p=logits.softmax(-1)
        q=p.mean(0)
        pred=p.argmax(-1)
        targets={k:(v.softmax(-1).mean(0),label) for k,(v,label) in bank.items()}
        torch.testing.assert_close(torch.cat([t[0] for t in targets.values()]),q)
        torch.testing.assert_close(q.sum(-1),torch.ones(len(y)))
        torch.save(targets,f'kd{epoch}.pt')
        top=logits.topk(2,dim=-1).values
        entropy=torch.special.entr(q).sum(-1).mean()
        js=entropy-torch.special.entr(p).sum(-1).mean()
        audit[epoch]=dict(logits_sha256=kd.digest(f'logits{epoch}.pt'),
            logit_gap=float((top[:,:,0]-top[:,:,1]).mean()),
            true_probability=float(q[torch.arange(len(y)),y].mean()),
            ensemble_acc=100*float((q.argmax(-1)==y).double().mean()),
            teacher_acc=100*float((pred==y).double().mean()),
            disagreement=100*float((pred!=pred[0]).any(0).double().mean()),
            entropy_nats=float(entropy),js_nats=float(js))
        print(epoch,audit[epoch],flush=True)
    Path('audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))


@torch.inference_mode()
def report():
    result={'train':kd.read(Path('audit.json')),'evaluation':{}}
    test=kd.loader(cfg,'test')
    for mode in ['teacher']+[f'kd{e}' for e in stages]:
        rows=[]
        for seed in seeds:
            d=Path(f'{mode}_{seed}')
            conf=kd.read(d/'config.json')
            assert conf['train_ids']==ids and conf['epochs']==100
            if mode!='teacher':
                assert conf['targets']==kd.digest(mode+'.pt')
            metrics=tr.evaluate(restore(d),test,'cpu')
            assert len(metrics.pop('labels'))==len(metrics.pop('predictions'))==1623
            rows.append(dict(seed=seed,**metrics))
        w=[100*r['weighted_f1'] for r in rows]
        result['evaluation'][mode]=dict(runs=rows,mean=mean(w),sd=stdev(w),
                                        acc=100*mean(r['accuracy'] for r in rows))
        print(mode,w,mean(w),stdev(w))
    Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    {'prepare':prepare,'report':report}[sys.argv[1]]()
