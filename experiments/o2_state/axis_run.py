import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from dialogue_mixer import train
from speaker_state import previous_indices, state_loss, WIDTH, PRIOR_WEIGHT
from axis import AxisModel

torch.set_num_threads(1)


def read(path):
    return json.loads(path.read_text())


def check(cfg,batch):
    batch['v'][0,0].zero_()
    for variant in ('W2','W3','W4'):
        torch.manual_seed(0)
        model = AxisModel(cfg,variant).eval()
        assert not any('output_inter' in k for k in model.state_dict())
        opt = torch.optim.AdamW(model.parameters(),lr=0.001)
        before = model.blocks[0].temporal.transition.weight.detach().clone()
        out = model(batch)
        if variant == 'W4':
            torch.manual_seed(0)
            original = AxisModel(cfg,'W2').eval()
            assert torch.equal(original(batch)['logits'],out['logits'])
        state_loss(out,batch['labels'],.3)['loss'].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        if variant == 'W4':
            assert all(b.temporal.mix_gate.weight.abs().sum()>0 for b in model.blocks)
        assert not torch.equal(before,model.blocks[0].temporal.transition.weight)
        out = model(batch)
        t = out['has_prior'][0].nonzero()[0].item()
        new = dict(batch)
        for k in 'tav':
            new[k]=batch[k].clone()
            new[k][:,t:]=torch.randn_like(new[k][:,t:])
        changed=model(new)
        torch.testing.assert_close(out['prior_logits'][:,:t+1],changed['prior_logits'][:,:t+1])
        torch.testing.assert_close(out['logits'][:,:t],changed['logits'][:,:t])
        assert not out['logits'][~batch['umask']].any()
        model.control('no_events')
        blind = model(batch)['logits']
        other = dict(batch)
        different = (batch['qmask']*batch['qmask'][:,t:t+1]).sum(-1)==0
        for k in 'tav':
            other[k] = torch.where(different[...,None],torch.randn_like(batch[k]),batch[k])
        torch.testing.assert_close(blind[:,t],model(other)['logits'][:,t])
        print(variant,cfg.dataset,'passed',flush=True)


@torch.no_grad()
def verify(data,cfg,dest,config,variant):
    meta = read(dest/'config.json')
    for k in ('train_dialogue_ids','test_dialogue_ids','source_sha256','pickle_sha256','model'):
        assert meta[k]==cfg[k]
    assert cfg['test_dialogue_ids']==data.dialogue_ids
    for k,v in cfg['training'].items():
        if k!='output':
            assert meta['training'][k]==v
    assert meta['training']['state_axis']==variant
    history=read(dest/'history.json')
    assert len(history)==cfg['training']['epochs']==read(dest/'status.json')['epochs']
    ckpt=torch.load(dest/'best_test.pt',map_location='cpu',weights_only=False)
    assert ckpt['epoch']==max(history,key=lambda r:r['weighted_f1'])['epoch']
    model=AxisModel(config,variant).eval()
    model.load_state_dict(ckpt['model'],strict=True)
    loader=train.DataLoader(data,batch_size=32,shuffle=False,collate_fn=train.collate_dialogues)
    values={k:[] for k in ('full','no_events','no_state','prior','prior_no_events','has','repeat','between')}
    for batch in loader:
        valid=batch['umask']
        p=previous_indices(batch['qmask'],valid)
        for mode in ('full','no_events','no_state'):
            model.control(mode)
            out=model(batch)
            assert torch.isfinite(out['logits']).all()
            pred=out['logits'].argmax(-1)
            values[mode].extend(pred[valid].tolist())
            if mode!='no_state':
                name='prior' if mode=='full' else 'prior_no_events'
                values[name].extend(out['prior_logits'].argmax(-1)[valid].tolist())
            if mode=='full':
                has=out['has_prior']
                values['has'].extend(has[valid].tolist())
                values['between'].extend((has & ((torch.arange(p.size(1))-p)>1))[valid].tolist())
                values['repeat'].extend(pred.gather(1,p.clamp_min(0))[valid].tolist())
    assert values['full']==read(dest/'best_test_predictions.json')['predictions']
    (dest/'audit.json').write_text(json.dumps(values))
    print(dest,ckpt['epoch'],'verified',flush=True)


def main(mode,ds,variant,seed):
    key=f'{ds}_O2_seed{seed}'
    cfg=read(Path('base')/key/'config.json')
    args=cfg['training']
    for name,digest in cfg['source_sha256'].items():
        assert hashlib.sha256((Path('code/dialogue_mixer')/name).read_bytes()).hexdigest()==digest
    h=hashlib.sha256()
    with open(args['pickle'],'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
    assert h.hexdigest()==cfg['pickle_sha256']
    config=train.MixerConfig(**cfg['model'])
    dest=Path('runs')/variant/key
    if mode=='train':
        train.build_model=lambda c:AxisModel(c,variant)
        train.dialogue_loss=state_loss
        train.run_training(argparse.Namespace(**{**args,'output':str(dest.resolve()),
            'state_axis':variant,'state_width':WIDTH,'forecast_weight':PRIOR_WEIGHT}),config)
        return
    data=train.CSSDialogueDataset(args['pickle'],ds,'train' if mode=='check' else 'test')
    if mode=='check':
        check(config,train.collate_dialogues([data[i] for i in range(5)]))
    else:
        verify(data,cfg,dest,config,variant)


if __name__=='__main__':
    main(*sys.argv[1:4],int(sys.argv[4]))
