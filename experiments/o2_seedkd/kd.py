"""Train a single O2 using frozen, seed-averaged probabilities on train only."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dialogue_mixer import train

SEEDS = (0, 1, 42)
ALPHA = 0.3


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(ds, seed):
    cfg = read(Path('base') / f'{ds}_O2_seed{seed}' / 'config.json')
    for name, h in cfg['source_sha256'].items():
        assert digest(Path('code/dialogue_mixer') / name) == h
    assert digest(cfg['training']['pickle']) == cfg['pickle_sha256']
    return cfg


def loader(cfg, split):
    data = train.CSSDialogueDataset(cfg['training']['pickle'], cfg['model']['dataset'], split)
    assert data.dialogue_ids == cfg[split + '_dialogue_ids']
    return train.DataLoader(data, batch_size=32, collate_fn=train.collate_dialogues)


def reload_model(cfg, path):
    model = train.build_model(train.MixerConfig(**cfg['model']))
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)
    assert ckpt['epoch'] == read(path.parent / 'best_test_metrics.json')['epoch']
    return model.eval()


@torch.no_grad()
def cache(ds, seeds=SEEDS):
    cfg = setup(ds, seeds[0])
    assert not set(cfg['train_dialogue_ids']).intersection(cfg['test_dialogue_ids'])
    teachers, hashes = [], {}
    for seed in seeds:
        other = setup(ds, seed)
        for key in ('model', 'classes', 'train_dialogue_ids', 'test_dialogue_ids', 'pickle_sha256'):
            assert other[key] == cfg[key]
        path = Path('base') / f'{ds}_O2_seed{seed}' / 'best_test.pt'
        teachers.append(reload_model(cfg, path))
        hashes[seed] = digest(path)
    targets = {}
    for batch in loader(cfg, 'train'):
        p = torch.stack([m(batch)['logits'].softmax(-1) for m in teachers]).mean(0)
        for key, probs, mask, labels in zip(batch['dialogue_ids'], p, batch['umask'], batch['labels']):
            assert key not in targets
            targets[key] = (probs[mask], labels[mask])
    assert list(targets) == cfg['train_dialogue_ids']
    torch.save(targets, ds + '.pt')
    Path(ds + '.json').write_text(json.dumps(dict(teachers=hashes, cache=digest(ds+'.pt'))))


def distill(output, labels, auxiliary_weight, class_weights=None):
    assert class_weights is None
    mask, teacher = output['target']
    logits = output['logits'][mask]
    ce = F.cross_entropy(logits, labels[mask])
    kl = F.kl_div(logits.log_softmax(-1), teacher, reduction='batchmean')
    return {'loss': (1 - ALPHA) * ce + ALPHA * kl}


def run(mode, ds, seed):
    cfg = setup(ds, seed)
    dest = Path('runs') / f'{ds}_O2_seed{seed}'
    args = cfg['training']
    config = train.MixerConfig(**cfg['model'])
    if mode == 'verify':
        assert read(dest/'status.json')['epochs'] == len(read(dest/'history.json')) == args['epochs']
        assert read(dest/'config.json')['parameter_count'] == cfg['parameter_count']
        model = reload_model(cfg, dest/'best_test.pt')
        scores = train.evaluate(model, loader(cfg, 'test'), 'cpu')
        assert scores == read(dest/'best_test_predictions.json')
        assert scores['weighted_f1'] == max(row['weighted_f1'] for row in read(dest/'history.json'))
        print(dest, 'verified')
        return
    meta = read(Path(ds+'.json'))
    assert digest(ds+'.pt') == meta['cache']
    targets = torch.load(ds+'.pt', map_location='cpu', weights_only=False)
    assert list(targets) == cfg['train_dialogue_ids']
    original = train.build_model

    def attach(model, inputs, output):
        if model.training:
            batch = inputs[0]
            mask = batch['umask']
            probs, labels = zip(*(targets[k] for k in batch['dialogue_ids']))
            assert torch.equal(torch.cat(labels), batch['labels'][mask].cpu())
            output['target'] = (mask, torch.cat(probs).to(mask.device))

    def build(c):
        model = original(c)
        model.register_forward_hook(attach)
        return model

    if mode == 'check':
        batch = next(iter(loader(cfg, 'train')))
        model = build(config)
        out = model(batch)
        mask, p = out['target']
        torch.testing.assert_close(p.sum(1), torch.ones(len(p)))
        loss = distill(out, batch['labels'], 0)['loss']
        z = out['logits'][mask]
        target = (1-ALPHA)*F.one_hot(batch['labels'][mask], p.size(1)) + ALPHA*p
        grad = torch.autograd.grad(loss, out['logits'], retain_graph=True)[0]
        torch.testing.assert_close(grad[mask], (z.softmax(-1)-target)/len(p))
        assert not grad[~mask].any()
        loss.backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
        assert 'target' not in model.eval()(batch)
        print(ds, 'passed')
        return
    assert mode == 'train'
    train.build_model = build
    train.dialogue_loss = distill
    train.run_training(argparse.Namespace(**dict(args, output=str(dest.resolve()),
                                                  kd_alpha=ALPHA, kd_meta=meta)), config)


if __name__ == '__main__':
    torch.set_num_threads(1)
    mode, ds, seed = sys.argv[1:]
    if mode == 'single':
        cache(ds, (int(seed),))
        run('check', ds, int(seed))
    elif mode == 'cache':
        cache(ds)
        run('check', ds, 0)
    else:
        run(mode, ds, int(seed))
