"""Sequential masked CE teachers, then ordinary O2 probability distillation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path.cwd()
BASE = ROOT.parent
SEEDS = (0, 1, 42)


def save(name, data):
    Path(name).write_text(json.dumps(data, indent=2))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gain(p, y):
    assert p.shape[:2] == (len(y), 4)
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
    gold = p.gather(2, y[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    return gold[:, 1:] - gold[:, :1]


def choose(g, active, draw):
    score, idx = g.masked_fill(~active, -torch.inf).max(-1)
    eligible = (score >= .05) & (active.sum(-1) > 1)
    drop = torch.nn.functional.one_hot(idx, 3).bool() & (eligible & (draw < .30))[..., None]
    return eligible, drop


class Policy:
    def __init__(self, seeds, bank, seed):
        self.gen = torch.Generator().manual_seed(20261215 + seed)
        self.bank = bank
        self.seeds = seeds
        self.counts = torch.zeros(4, dtype=torch.long)

    def apply(self, ids, batch):
        valid = batch['umask'].bool()
        g = pad_sequence([self.bank[k] for k in ids], batch_first=True).to(valid.device)
        active = torch.stack([batch[m].norm(dim=-1)>1e-6 for m in 'tav'], -1)
        if 'physical_available' in batch:
            active &= batch['physical_available'].bool()
        active &= valid[..., None]
        eligible, drop = choose(g, active, torch.rand(valid.shape, generator=self.gen).to(valid.device))
        self.counts += torch.cat([eligible.sum().view(1),drop.sum((0,1))]).cpu()
        out = dict(batch, physical_available=active & ~drop)
        for i,m in enumerate('tav'):
            out[m] = batch[m].masked_fill(drop[...,i,None], 0.)
        return out


@torch.no_grad()
def replay(model, iterator):
    model.eval()
    predictions = []
    for ids, b in iterator():
        views = []
        for key in ('','t','a','v'):
            x = dict(b)
            if key:
                x[key] = torch.zeros_like(x[key])
                x.pop('physical_available', None)
            z = model(x)
            if isinstance(z,dict):
                z = z['logits']
            views.append(z[b['umask']].softmax(-1).cpu())
        predictions.append(torch.stack(views,1))
    return torch.cat(predictions)


def main(ds, role, seed):
    torch.set_num_threads(1)
    is_m3 = ds in ('f1','f2','f3','f4')
    assert is_m3 or ds in ('iemocap','meld')
    assert role in ('teacher','student','check') and seed in SEEDS
    dest = ROOT/f'{ds}_{role}_{seed}'
    dest.mkdir()
    os.chdir(dest)
    if is_m3:
        from experiments.o2_m3ed import run
        arch = BASE/'O2_M3ED_20261213'/ds
        cfg = json.loads((arch/'config.json').read_text())
        raw = Path('/data2/yb/datasets/M3ED/official')
        path = raw/cfg['pickle']
        assert digest(path)==cfg['sha256']
        data = run.load(raw,path)
        def iterator():
            return run.batches(data['train'],'cpu')
        old = arch/'ce_0/best.pt'
    else:
        arch = BASE/'O2_KDHigh_20261213'/ds
        sys.path[:0] = [str(arch/'code'),str(arch)]
        import kd
        for name in ('code','base','source_commit.txt'):
            Path(name).symlink_to(arch/name)
        cfg = kd.setup(ds,seed)
        assert cfg['training']['causal'] and not cfg['training']['class_weight']
        def iterator():
            for b in kd.loader(cfg,'train'):
                yield b['dialogue_ids'],dict(b,y=b['labels'])
        old = arch/'base'/f'{ds}_O2_seed0/best_test.pt'
    ids, labels = [], []
    for keys,b in iterator():
        ids.extend(keys)
        labels.extend(y[v.bool()] for y,v in zip(b['y'],b['umask']))
    lengths = [len(y) for y in labels]
    y = torch.cat(labels)
    assert len(set(ids))==len(ids)
    src = BASE/'O2_Redundancy_20261215'/f'{ds}_0_train.npz'
    ref = np.load(src)
    assert ref['digest'].item()==digest(old)
    assert np.array_equal(y.numpy(),ref['y']) and np.array_equal(lengths,ref['lengths'])
    probs = [torch.from_numpy(ref['p']).float()]
    hashes = [digest(src)]
    prior = SEEDS if role=='student' else SEEDS[:SEEDS.index(seed)]
    for s in prior[1:]:
        folder = ROOT/f'{ds}_teacher_{s}'
        assert (folder/'verified').exists()
        archive = folder/'views.pt'
        r = torch.load(archive,weights_only=True)
        assert r['ids']==list(map(str,ids)) and torch.equal(r['y'],y)
        probs.append(r['p'])
        hashes.append(digest(archive))
    meta = dict(seed=seed,role=role,ds=ds,teachers=prior,hashes=hashes,config=cfg,
                threshold=.05,rate=.30,torch=str(torch.__version__),cuda=torch.version.cuda,
                visible=os.environ['CUDA_VISIBLE_DEVICES'],code=digest(__file__))
    save('protocol.json',meta)
    signal = torch.stack([gain(p,y) for p in probs]).amin(0)
    policy = Policy(prior,dict(zip(ids,signal.split(lengths))),seed)
    if role=='check':
        keys,b = next(iterator())
        x = policy.apply(keys,b)
        assert not x['physical_available'][~b['umask'].bool()].any()
        net = run.O2('m3ed_is10' if ds=='f1' else 'm3ed') if is_m3 else kd.reload_model(cfg,old)
        if is_m3:
            net.load_state_dict(torch.load(old,map_location='cpu',weights_only=True))
        net.train()
        opt = torch.optim.AdamW(net.parameters())
        z = net(x)
        z = z if is_m3 else z['logits']
        v = x['umask'].bool()
        loss = torch.nn.functional.cross_entropy(z[v],x['y'][v])
        loss.backward()
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
        w = net.classifier.weight.detach().clone()
        opt.step()
        assert not torch.equal(w,net.classifier.weight)
        print(ds,len(y),policy.counts,loss.item())
    elif is_m3:
        target = None
        if role=='teacher':
            original = run.batches
            def batches(rows,device,shuffle=False,batch_size=32):
                for keys,b in original(rows,device,shuffle,batch_size):
                    yield keys,policy.apply(keys,b) if shuffle else b
            run.batches = batches
        else:
            target = dict(zip(ids,torch.stack([p[:,0] for p in probs]).split(lengths,1)))
        curve = []
        def peak(model, epoch):
            curve.append(run.score(model,data['test'],'cuda'))
            save('curve.json',curve)
        net = run.fit(data,target,seed,'cuda',cfg['epochs'],Path.cwd(),lr=cfg['lr'],
                      dropout=cfg['dropout'],batch_size=cfg['batch_size'],
                      epoch_hook=peak if target is not None else None)
        if curve:
            assert len(curve)==cfg['epochs']
            print('peak',max(r['wf1'] for r in curve))
    elif role=='teacher':
        tr = kd.train
        args = argparse.Namespace(**cfg['training'])
        args.output = str(dest/'fit')
        build = tr.build_model
        def create(c):
            net = build(c)
            def pre(model,inputs):
                if model.training:
                    b = inputs[0]
                    return (policy.apply(b['dialogue_ids'],b),)
            net.register_forward_pre_hook(pre)
            return net
        tr.build_model = create
        tr.run_training(args,tr.MixerConfig(**cfg['model']))
        tr.build_model = build
        assert len(kd.read(Path('fit/history.json')))==args.epochs
        net = kd.reload_model(cfg,Path('fit/best_test.pt'))
        assert tr.evaluate(net,kd.loader(cfg,'test'),'cpu')==kd.read(Path('fit/best_test_predictions.json'))
    else:
        q = torch.stack([p[:,0] for p in probs]).mean(0)
        torch.save(dict(zip(ids,zip(q.split(lengths),labels))),ds+'.pt')
        save(ds+'.json',dict(cache=digest(ds+'.pt'),teachers=hashes,method='gain',alpha=1.))
        kd.ALPHA = 1.
        if seed==0:
            kd.run('check',ds,seed)
        kd.run('train',ds,seed)
        kd.run('verify',ds,seed)
    if role=='teacher':
        save('mask.json',policy.counts.tolist())
        assert 0 < policy.counts[1:].sum() < policy.counts[0]
        p = replay(net.cpu(),iterator)
        gain(p,y)
        torch.save(dict(ids=list(map(str,ids)),y=y,p=p),'views.pt')
    Path('verified').touch()


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
