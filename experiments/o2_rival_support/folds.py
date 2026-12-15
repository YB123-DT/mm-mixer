"""IEMOCAP internal validation using frozen downstream teachers for each held-out session."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from dialogue_mixer import train as tr
from audit import votes,BASE,sha256,read

CV = Path('../MM_Mixer_O2General_20261212/runs')
SEEDS=(0,1,42)


def reference(fold,seed):
    return CV/f'baseline-Ses0{fold}-iemocap_O2_seed{seed}'


def config(fold,seed):
    cfg=read(reference(fold,seed)/'config.json')
    assert cfg['model']==read(BASE/'base/iemocap_O2_seed0/config.json')['model']
    assert cfg['selection']=='strict_peak_dev_wf1' and cfg['training']['seed']==seed
    assert all(d.startswith(f'Ses0{fold}') for d in cfg['dev_dialogue_ids'])
    assert set(cfg['train_dialogue_ids']).isdisjoint(cfg['dev_dialogue_ids'])
    return cfg


def data(cfg,split):
    ds=tr.CSSDialogueDataset(cfg['training']['pickle'],'iemocap',split,dialogue_ids=cfg[split+'_dialogue_ids'])
    return tr.DataLoader(ds,batch_size=32,collate_fn=tr.collate_dialogues)


def reload_net(folder,cfg):
    path=folder/'best_dev.pt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    assert checkpoint['epoch']==read(folder/'best_dev_metrics.json')['epoch']
    net=tr.build_model(tr.MixerConfig(**cfg['model']))
    net.load_state_dict(checkpoint['model'],strict=True)
    return net.cuda().eval()


@torch.no_grad()
def cache(fold):
    cfg=config(fold,0)
    keys=cfg['train_dialogue_ids']
    metadata={}
    nets=[]
    for s in SEEDS:
        folder=reference(fold,s)
        for k in ('train_dialogue_ids','dev_dialogue_ids','classes','pickle_sha256'):
            assert cfg[k]==config(fold,s)[k]
        sha=sha256((folder/'best_dev.pt').read_bytes()).hexdigest()
        assert sha==read(folder/'verify.json')['sha']
        net=reload_net(folder,cfg)
        assert tr.evaluate(net,data(cfg,'dev'),'cuda')==read(folder/'best_dev_predictions.json')
        metadata[s]={'hash':sha,'epoch':read(folder/'best_dev_metrics.json')['epoch']}
        nets.append(net)
    probs,labels,ids,lengths=[],[],[],[]
    for batch in data(cfg,'train'):
        b=tr.move_batch(batch,'cuda')
        mask=b['umask'].bool()
        probs.append(torch.stack([net(b)['logits'][mask].softmax(1) for net in nets],1).cpu())
        labels.append(b['labels'][mask].cpu())
        lengths.extend(mask.sum(1).tolist())
        ids.extend(batch['dialogue_ids'])
    assert keys==ids and all(not k.startswith(('Ses05',f'Ses0{fold}')) for k in keys)
    whole=torch.load('iemocap.bundle',weights_only=False)
    offsets=dict(zip(whole['keys'],torch.arange(len(whole['y'])).split(whole['lengths'])))
    ix=torch.cat([offsets[k] for k in keys])
    p,y=torch.cat(probs),torch.cat(labels)
    assert torch.equal(whole['y'][ix],y)
    torch.testing.assert_close(p.sum(-1),torch.ones(len(y),3))
    torch.save(dict(keys=keys,lengths=lengths,p=p,y=y,h=whole['h'][ix],valid=whole['valid'][ix],
                    names=cfg['classes'],teachers=metadata),f'cv{fold}.bundle')
    print(fold,len(keys),len(y),float((p.mean(1).argmax(1)!=y).float().mean()),metadata,flush=True)


def train(fold,mode,s,bank_path,out):
    cfg=config(fold,s)
    bundle=torch.load(f'cv{fold}.bundle',weights_only=False)
    assert cfg['train_dialogue_ids']==bundle['keys']
    q=torch.load(bank_path,weights_only=True)
    assert q.shape==bundle['p'].mean(1).shape and torch.isfinite(q).all()
    torch.testing.assert_close(q.sum(1),torch.ones(len(q)))
    bank=dict(zip(bundle['keys'],zip(q.split(bundle['lengths']),bundle['y'].split(bundle['lengths']))))
    args=argparse.Namespace(**cfg['training'])
    args.output=str(out.resolve())
    args.kd_mode=mode
    args.target_sha256=sha256(bank_path.read_bytes()).hexdigest()
    args.teacher_info=bundle['teachers']
    assert args.selection=='dev' and args.train_ids==bundle['keys'] and args.dev_ids==cfg['dev_dialogue_ids']
    original=tr.build_model
    def hook(model,inputs,output):
        if model.training:
            b=inputs[0]
            mask=b['umask'].bool()
            probs,labels=zip(*(bank[k] for k in b['dialogue_ids']))
            assert torch.equal(torch.cat(labels),b['labels'][mask].cpu())
            output['kd']=(mask,torch.cat(probs).to(mask.device))
    def create(c):
        net=original(c)
        net.register_forward_hook(hook)
        return net
    def loss(output,labels,auxiliary_weight,class_weights=None):
        mask,target=output['kd']
        z=output['logits']
        assert class_weights is None
        val=F.kl_div(z[mask].log_softmax(-1),target,reduction='batchmean')
        if not getattr(loss,'checked',False):
            grad=torch.autograd.grad(val,z,retain_graph=True)[0]
            torch.testing.assert_close(grad[mask]*len(target),z[mask].softmax(1)*target.sum(1,keepdim=True)-target)
            assert not grad[~mask].any()
            loss.checked=True
        return dict(loss=val)
    tr.build_model,tr.dialogue_loss=create,loss
    tr.run_training(args,tr.MixerConfig(**cfg['model']))
    tr.build_model=original
    history=read(out/'history.json')
    assert len(history)==100 and loss.checked
    net=reload_net(out,cfg)
    ref=read(out/'best_dev_predictions.json')
    assert tr.evaluate(net,data(cfg,'dev'),'cuda')==ref
    best=max(history,key=lambda h:h['weighted_f1'])
    assert best['weighted_f1']==ref['weighted_f1'] and best['epoch']==read(out/'best_dev_metrics.json')['epoch']
    record=dict(seed=s,fold=fold,mode=mode,wf1=100*ref['weighted_f1'],epoch=best['epoch'],
                acc=100*ref['accuracy'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],n=len(ref['labels']),
                target=args.target_sha256,checkpoint=sha256((out/'best_dev.pt').read_bytes()).hexdigest())
    (out/'verified.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    if sys.argv[1]=='cache':
        cache(int(sys.argv[2]))
    else:
        _,_,fold,mode,s,folder=sys.argv
        train(int(fold),mode,int(s),Path(folder)/f'cv{fold}_{mode}.pt',Path(folder)/f'cv{fold}_{mode}_{s}')
