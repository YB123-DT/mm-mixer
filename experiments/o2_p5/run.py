"""Run in an isolated dataset/window directory with archived O2 on PYTHONPATH."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import textwrap
from types import MethodType
import torch
import kd

ds, window, action, s = sys.argv[1:]
seed = int(s)
assert window in ('1','2','all') and ds in ('iemocap','meld') and seed in kd.SEEDS
cfg = kd.setup(ds,seed)
assert cfg['model']['causal'] and not set(cfg['train_dialogue_ids']).intersection(cfg['test_dialogue_ids'])
kd.ALPHA = 1.
torch.set_num_threads(1)


def folder(i):
    return Path('teachers')/f'{ds}_O2_seed{i}'


def open_window(net,w):
    assert len(net.blocks)==2 and all(b.temporal.causal for b in net.blocks)
    layer = net.blocks[1].temporal
    if w=='all':
        layer.causal=False
    else:
        fn = type(layer).forward
        src = textwrap.dedent(inspect.getsource(fn))
        key = 'positions[None, :] <= positions[:, None]'
        assert src.count(key)==1
        scope = dict(fn.__globals__)
        exec(src.replace(key,key+' + '+str(int(w))),scope)
        layer.forward = MethodType(scope['forward'],layer)
    return net


def teacher(i):
    path = folder(i)
    record = kd.read(path/'config.json')
    assert record['training']['last_layer_lookahead']==window
    for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256','classes'):
        assert record[k]==cfg[k]
    net = open_window(kd.reload_model(cfg,path/'best_test.pt'),window)
    metrics = kd.train.evaluate(net,kd.loader(cfg,'test'),'cpu')
    assert metrics==kd.read(path/'best_test_predictions.json')
    history = kd.read(path/'history.json')
    assert len(history)==cfg['training']['epochs']
    assert metrics['weighted_f1']==max(r['weighted_f1'] for r in history)
    return net


@torch.no_grad()
def cache():
    teachers = [teacher(i) for i in kd.SEEDS]
    targets = {}
    for b in kd.loader(cfg,'train'):
        p = torch.stack([net(b)['logits'].softmax(-1) for net in teachers]).mean(0)
        for key,q,valid,y in zip(b['dialogue_ids'],p,b['umask'],b['labels']):
            assert key not in targets
            targets[key]=(q[valid],y[valid])
    assert list(targets)==cfg['train_dialogue_ids']
    torch.save(targets,ds+'.pt')
    meta=dict(alpha=1.,temperature=1.,last_layer_lookahead=window,cache=kd.digest(ds+'.pt'),
              teachers={i:kd.digest(folder(i)/'best_test.pt') for i in kd.SEEDS})
    Path(ds+'.json').write_text(json.dumps(meta,indent=2))


def check():
    torch.manual_seed(123)
    batch = next(iter(kd.loader(cfg,'train')))
    net = kd.train.build_model(kd.train.MixerConfig(**cfg['model'])).eval()
    def dependence():
        b = dict(batch,t=batch['t'].detach().requires_grad_())
        i = int(b['umask'].sum(1).argmax())
        n = int(b['umask'][i].sum())
        assert n>4
        z=net(b)['logits'][i,1,0]
        g=torch.autograd.grad(z,b['t'])[0][i].abs().sum(-1)
        assert torch.isfinite(g).all() and g[n:].sum()==0
        return int(g.nonzero()[-1])-1
    assert dependence()==0
    open_window(net,window)
    last=int(batch['umask'].sum(1).max())-2
    assert dependence()==(last if window=='all' else int(window))
    net.train()
    before=net.blocks[1].temporal.qkv.weight.detach().clone()
    loss=net(batch)['logits'][batch['umask']].square().mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0).step()
    assert not torch.equal(net.blocks[1].temporal.qkv.weight,before)
    print(ds,window,'passed')


if action=='check':
    check()
elif action=='teacher':
    original=kd.train.build_model
    kd.train.build_model=lambda config:open_window(original(config),window)
    args=dict(cfg['training'],last_layer_lookahead=window,output=str(folder(seed).resolve()))
    kd.train.run_training(argparse.Namespace(**args),kd.train.MixerConfig(**cfg['model']))
elif action=='cache':
    cache()
    kd.run('check',ds,seed)
else:
    assert action in ('train','verify')
    assert kd.read(Path(ds+'.json'))['last_layer_lookahead']==window
    kd.run(action,ds,seed)
