"""Collect train-only probabilities from frozen O2 models supervised by individual annotations."""
from pathlib import Path
import os
import torch
from folds import tr, data, read, sha256, SEEDS
from audit import M3
from experiments.o2_m3ed import run as m3

FULL = Path('../O2_SupportFull_20261215')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


@torch.no_grad()
def iemocap(b, fold, *, direct=False):
    mode, group = ('direct', 'directfit') if direct else ('human', 'split')
    full = Path('../O2_DirectVote_20261215') if direct else FULL
    probs, metadata = [], {}
    for seed in SEEDS:
        if fold:
            folder = Path(group) / f'cv{fold}_{mode}_{seed}'
            path = folder / 'best_dev.pt'
            stamp = read(folder/'verified.json')
            assert stamp['checkpoint'] == digest(path)
            assert stamp['target'] == digest(Path(group)/f'cv{fold}_{mode}.pt')
        else:
            job = full/f'iemocap_{mode}_{seed}'
            assert (job/'verified').exists()
            folder = job/f'runs/iemocap_O2_seed{seed}'
            path = folder/'best_test.pt'
            assert read(job/'iemocap.json')['cache'] == digest(job/'iemocap.pt')
        cfg = read(folder/'config.json')
        assert cfg['train_dialogue_ids'] == b['keys'] and cfg['training']['seed'] == seed
        assert cfg['model']['causal'] and cfg['model']['block_order'] == 'O2'
        model = tr.build_model(tr.MixerConfig(**cfg['model']))
        snap = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(snap['model'], strict=True)
        model.eval().cuda()
        split = 'dev' if fold else 'test'
        result = read(folder/f'best_{split}_predictions.json')
        # Check the model code path without using evaluation outputs as training targets.
        assert tr.evaluate(model, data(cfg, split), 'cuda') == result
        history = read(folder/'history.json')
        assert snap['epoch'] == max(history, key=lambda v:v['weighted_f1'])['epoch']
        ids, ps, ys = [], [], []
        for batch in data(cfg, 'train'):
            inp = tr.move_batch(batch, 'cuda')
            mask = inp['umask'].bool()
            ps.append(model(inp)['logits'][mask].softmax(1).cpu())
            ys.append(inp['labels'][mask].cpu())
            ids.extend(batch['dialogue_ids'])
        assert ids == b['keys'] and torch.equal(torch.cat(ys), b['y'])
        metadata[seed] = dict(checkpoint=digest(path), epoch=snap['epoch'], selection=split)
        probs.append(torch.cat(ps))
    return torch.stack(probs, 1), metadata


@torch.no_grad()
def m3ed(b):
    cfg = read(FULL/'f4_human_0/config.json')
    d = m3.load(M3, M3/cfg['pickle'])
    assert b['keys'] == list(d['train']) and torch.equal(b['y'], torch.cat([v[-1] for v in d['train'].values()]))
    models, metadata = [], {}
    for seed in SEEDS:
        folder = FULL/f'f4_human_{seed}'
        path = folder/'best.pt'
        assert (folder/'verified').exists() and digest(folder/'f4.pt') == read(folder/'f4.json')['cache']
        net = m3.O2('m3ed')
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        net.cuda().eval()
        record = read(folder/'metrics.json')
        assert record['seed'] == seed and record['selection'] == 'val_wf1'
        assert m3.score(net, d['val'], 'cuda') == record['val'][record['epoch']-1]
        metadata[seed] = dict(checkpoint=digest(path), epoch=record['epoch'], selection='val')
        models.append(net)
    bank = m3.cache(models, d['train'], 'cuda')
    assert list(bank) == b['keys']
    return torch.cat(list(bank.values()), 1).transpose(0, 1), metadata


if __name__ == '__main__':
    torch.set_num_threads(1)
    print('device', os.environ['CUDA_VISIBLE_DEVICES'], flush=True)
    for ds in ['cv1', 'cv2', 'cv3', 'cv4', 'iemocap', 'f4']:
        b = torch.load(ds+'.bundle', weights_only=False)
        t, hashes = m3ed(b) if ds=='f4' else iemocap(b, int(ds[-1]) if ds.startswith('cv') else None)
        assert t.shape == b['p'].shape and torch.isfinite(t).all()
        torch.testing.assert_close(t.sum(-1), torch.ones_like(t[...,0]))
        path = Path(ds+'.panel')
        torch.save(dict(hashes=hashes, probs=t, keys=b['keys'], y=b['y']), path)
        print(ds, digest(path), tuple(t.shape), hashes, flush=True)
