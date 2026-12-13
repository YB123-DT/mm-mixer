"""Run from an isolated copy of the original BlockOrder code with PYTHONPATH=code."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from dialogue_mixer.train import (CSSDialogueDataset, DataLoader, MixerConfig, build_model,
                                  collate_dialogues, evaluate, run_training)

torch.set_num_threads(1)


def read(path):
    return json.loads(path.read_text())


def verify_source(cfg):
    for name, digest in cfg['source_sha256'].items():
        assert hashlib.sha256((Path('code/dialogue_mixer') / name).read_bytes()).hexdigest() == digest
    h = hashlib.sha256()
    with open(cfg['training']['pickle'], 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    assert h.hexdigest() == cfg['pickle_sha256']


def check_local(model, batch):
    model.eval()
    with torch.no_grad():
        z = model(batch)['logits']
        assert torch.isfinite(z).all()
        # Independent single-utterance forward, including absent modalities.
        for t in (0, 1, batch['umask'].shape[1] - 1):
            single = {k: v[:, t:t+1] if torch.is_tensor(v) and v.ndim >= 2 else v
                      for k, v in batch.items()}
            single['lengths'] = single['umask'].sum(1)
            assert torch.allclose(z[:, t:t+1], model(single)['logits'], atol=3e-5, rtol=1e-4)


def mask_history(module, args, output):
    # Evaluate the original temporal layer on length-one sequences, keeping self attention.
    x, valid, q = args
    return module.forward(x.flatten(0, 1)[:, None], valid.flatten(0, 1)[:, None],
                          q.flatten(0, 1)[:, None]).reshape_as(x)


def run(ds, seed, mode):
    key = f'{ds}_O2_seed{seed}'
    base = Path('base') / key
    dest = Path('runs') / key
    cfg = read(base / 'config.json')
    verify_source(cfg)
    args = cfg['training']
    assert args['seed'] == seed and args['dataset'] == ds and args['selection'] == 'test'
    assert cfg['model']['block_order'] == 'O2' and cfg['model']['causal']
    disabled = dict(temporal_axis=False, temporal_upgrade=False, speaker_decoupling=False)
    reduced = MixerConfig(**{**cfg['model'], **disabled})
    if mode == 'train':
        run_training(argparse.Namespace(**{**args, **disabled, 'output': str(dest.resolve())}), reduced)
        return
    data = CSSDialogueDataset(args['pickle'], ds, 'test')
    assert data.dialogue_ids == cfg['test_dialogue_ids']
    batch = collate_dialogues([data[0], data[1]])
    batch['v'][0, 0].zero_()
    if mode == 'check':
        model = build_model(reduced)
        assert not any('.temporal.' in k for k in model.state_dict())
        check_local(model, batch)
        model.train()
        model(batch)['logits'].square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print(ds, 'passed')
        return
    loader = DataLoader(data, batch_size=args['batch_size'], collate_fn=collate_dialogues)
    source = base if mode == 'mask' else dest
    checkpoint = torch.load(source / 'best_test.pt', map_location='cpu', weights_only=False)
    model = build_model(MixerConfig(**cfg['model']) if mode == 'mask' else reduced)
    model.load_state_dict(checkpoint['model'], strict=True)
    ref = read(source / 'best_test_predictions.json')
    assert evaluate(model, loader, torch.device('cpu')) == ref
    if mode == 'mask':
        for block in model.blocks:
            block.temporal.register_forward_hook(mask_history)
        check_local(model, batch)
        result = evaluate(model, loader, torch.device('cpu'))
        assert result['labels'] == ref['labels']
        (Path('masked') / (key + '.json')).write_text(json.dumps(result))
    else:
        check_local(model, batch)
        saved = read(dest / 'config.json')
        for k in ('train_dialogue_ids', 'test_dialogue_ids', 'pickle_sha256', 'source_sha256'):
            assert saved[k] == cfg[k]
        history = read(dest / 'history.json')
        assert len(history) == args['epochs'] and read(dest / 'status.json')['state'] == 'complete'
        assert checkpoint['epoch'] == max(history, key=lambda r: r['weighted_f1'])['epoch']
    print(key, mode, checkpoint['epoch'], 'verified', flush=True)


if __name__ == '__main__':
    mode, ds, *seeds = sys.argv[1:]
    for seed in seeds:
        run(ds, int(seed), mode)
