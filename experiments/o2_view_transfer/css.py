"""Keep the original CSS O2 protocol, changing one supervision or input view at a time."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from transfer import mask_input

ROOT = Path.cwd()
ARCHIVE = ROOT.parent/'O2_KDHigh_20261213'


def tv_only(batch):
    out = dict(batch, a=torch.zeros_like(batch['a']))
    if 'physical_available' in out:
        out['physical_available'] = out['physical_available'].clone()
        out['physical_available'][..., 1] = False
    return out


def apply_tv(net, args):
    return (tv_only(args[0]),)


def launch_teacher(kd, ds, mode, seed):
    cfg = kd.setup(ds, seed)
    tr = kd.train
    assert mode in ('tv','la')
    args = argparse.Namespace(**cfg['training'])
    assert not args.class_weight and args.causal and args.block_order == 'O2'
    model_cfg = tr.MixerConfig(**cfg['model'])
    assert not model_cfg.use_auxiliary_supervision
    args.output = str(Path.cwd()/'fit')
    args.teacher_view = 'tv' if mode == 'tv' else 'tav'
    args.teacher_la = .25 if mode == 'la' else 0.
    if mode == 'tv':
        original = tr.build_model

        def create(c):
            net = original(c)
            net.register_forward_pre_hook(apply_tv)
            return net
        tr.build_model = create
    else:
        counts = torch.tensor(cfg['train_class_counts'])
        assert torch.equal(counts, torch.bincount(torch.cat(
            [b['labels'][b['umask']] for b in kd.loader(cfg,'train')])))
        prior = (counts/counts.sum()).cuda()

        def loss(out, labels, auxiliary_weight, class_weights=None):
            mask = out['umask'].bool()
            assert class_weights is None and torch.all(labels[mask] >= 0)
            z = out['logits'][mask]
            return {'loss': F.cross_entropy(z + .25*prior.log(), labels[mask])}
        tr.dialogue_loss = loss
    tr.run_training(args, model_cfg)
    folder = Path('fit')
    net = kd.reload_model(cfg, folder/'best_test.pt')
    if mode == 'tv':
        batch = next(iter(kd.loader(cfg, 'train')))
        with torch.inference_mode():
            out = net(batch)
            assert not out['physical_available'][...,1].any()
            torch.testing.assert_close(out['logits'], net(dict(batch, a=torch.randn_like(batch['a'])))['logits'])
    hist = kd.read(folder/'history.json')
    assert len(hist) == args.epochs
    best = kd.read(folder/'best_test_metrics.json')
    assert best['weighted_f1'] == max(r['weighted_f1'] for r in hist)
    assert tr.evaluate(net, kd.loader(cfg,'test'), 'cpu') == kd.read(folder/'best_test_predictions.json')
    if mode == 'la':
        ref = ROOT.parent/'MM_Mixer_O2Losses_20261212_Trajectory'/'runs'/f'{ds}_LA25_{seed}'
        prev = kd.read(ref/'trajectory.json')
        prior_best = max(prev, key=lambda r:r['wf1'])
        same = sum(x['weighted_f1']==r['wf1'] for x,r in zip(hist,prev))
        Path('la_replay.json').write_text(json.dumps(dict(
            equal_epochs=same, epochs=args.epochs, peak_match=prior_best['epoch']==best['epoch']
            and prior_best['wf1']==best['weighted_f1'], old_epoch=prior_best['epoch'],
            old_wf1=prior_best['wf1'], new_epoch=best['epoch'], new_wf1=best['weighted_f1'])))
        assert same == args.epochs, (same, args.epochs)
    Path('verified').touch()


@torch.no_grad()
def prepare(kd, ds, mode):
    cfg = kd.setup(ds, 0)
    old = ARCHIVE/ds/'T1_A1'
    meta = kd.read(old/f'{ds}.json')
    assert kd.digest(old/f'{ds}.pt') == meta['cache']
    orig = torch.load(old/f'{ds}.pt', map_location='cpu', weights_only=False)
    assert list(orig) == cfg['train_dialogue_ids']
    assert not set(orig).intersection(cfg['test_dialogue_ids'])
    nets, hashes = [], {}
    for seed in kd.SEEDS:
        if mode == 'reuse':
            d = ARCHIVE/ds/f'base/{ds}_O2_seed{seed}'
            assert kd.digest(d/'best_test.pt') == meta['teachers'][str(seed)]
        else:
            job = ROOT/f'{ds}_{mode}_{seed}'
            assert (job/'verified').is_file()
            d = job/'fit'
        conf = kd.read(d/'config.json')
        assert all(cfg[k] == conf[k] for k in ('train_dialogue_ids','test_dialogue_ids','model','pickle_sha256'))
        assert conf['training']['seed'] == seed
        model = kd.reload_model(cfg, d/'best_test.pt')
        if mode in ('tv', 'reuse'):
            model.register_forward_pre_hook(apply_tv)
        nets.append(model)
        hashes[seed] = kd.digest(d/'best_test.pt')
    probs = {}
    for batch in kd.loader(cfg, 'train'):
        mean = torch.stack([net(batch)['logits'].softmax(-1) for net in nets]).mean(0)
        for k, q, valid, label in zip(batch['dialogue_ids'], mean, batch['umask'],batch['labels']):
            q, gt = q[valid], label[valid]
            assert k not in probs and torch.equal(gt, orig[k][1])
            probs[k] = (q, gt)
    assert list(probs) == list(orig)
    torch.save(probs, ROOT/f'{ds}_{mode}.pt')
    controls = ('mix', 'mask', 'masktext') if ds == 'meld' else ('mix', 'mask')
    assert mode in ('tv', 'la', 'reuse')
    recipes = {'tv': controls, 'la': ('laonly',), 'reuse': ('reuse',)}
    for method in recipes[mode]:
        dual = method in ('mix', 'reuse')
        bank = {}
        for k, (p, y) in orig.items():
            other = probs[k][0]
            q = .5*(p+other) if dual else other if method=='laonly' else p
            torch.testing.assert_close(q.sum(1), torch.ones(len(q)))
            assert q.isfinite().all() and q.min() >= 0
            bank[k] = (q, y)
        teacher_meta = dict(source_cache=meta['cache'], temperature=1., alpha=1., method=method,
                            teacher_view='tv+tav' if dual else 'tav',
                            includes_tv=dual, teacher_tau=.25 if method=='laonly' else 0.,
                            teachers={} if method=='laonly' else meta['teachers'],
                            extra_teachers=hashes if method in ('mix','laonly') else {},
                            mask_key={'mask':'a','masktext':'t'}.get(method, ''),
                            mask_rate=.3 if method.startswith('mask') else 0.)
        dest = ROOT/f'{ds}_{method}'
        dest.mkdir()
        target = dest/f'{ds}.pt'
        torch.save(bank, target)
        teacher_meta.update(cache=kd.digest(target), true_mass=float(torch.cat(
            [p[torch.arange(len(y)),y] for p,y in bank.values()]).mean()))
        (dest/f'{ds}.json').write_text(json.dumps(teacher_meta, indent=2))


def launch_student(kd, ds, mode, seed):
    for ext in ('json','pt'):
        f = f'{ds}.{ext}'
        Path(f).symlink_to(ROOT/f'{ds}_{mode}'/f)
    meta = kd.read(Path(ds+'.json'))
    assert meta['method']==mode
    kd.ALPHA = 1.
    if seed == 0:
        kd.run('check', ds, seed)
    counts = [0, 0]
    if mode.startswith('mask'):
        rng = torch.Generator(device='cuda').manual_seed(20261215+seed)
        original = kd.train.build_model

        def create(cfg):
            net = original(cfg)

            def pre(model, inputs):
                if not model.training:
                    return None
                b,n,d = mask_input(inputs[0], meta['mask_key'], rng, meta['mask_rate'])
                counts[0] += n
                counts[1] += d
                return (b,)
            net.register_forward_pre_hook(pre)
            return net
        kd.train.build_model = create
    kd.run('train', ds, seed)
    kd.run('verify', ds, seed)
    assert 0 < counts[1] < counts[0] if mode.startswith('mask') else counts == [0,0]
    Path('mask.json').write_text(json.dumps(dict(eligible=counts[0], removed=counts[1])))
    Path('verified').touch()


def main():
    role, ds, mode, seed = sys.argv[1:]
    seed = int(seed)
    assert ds in ('iemocap','meld') and seed in (0,1,42)
    base = ARCHIVE/ds
    sys.path[:0] = [str(base/'code'),str(base)]
    import kd
    assert Path(kd.__file__).resolve() == (base/'kd.py').resolve()
    torch.set_num_threads(1)
    if role == 'cache':
        os.chdir(base)
        return prepare(kd, ds, mode)
    job = ROOT/f'{ds}_{mode}_{seed}'
    job.mkdir()
    os.chdir(job)
    for name in ('base', 'code', 'source_commit.txt'):
        Path(name).symlink_to(base/name)
    if role == 'teacher':
        launch_teacher(kd, ds, mode, seed)
    else:
        assert role == 'student'
        launch_student(kd, ds, mode, seed)


if __name__ == '__main__':
    main()
