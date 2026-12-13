import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from dialogue_mixer import train
from speaker_state import SpeakerFilter, state_loss, PRIOR_WEIGHT, WIDTH, recurrence

torch.set_num_threads(1)


def read(path):
    return json.loads(path.read_text())


def check(cfg, batch):
    torch.manual_seed(0)
    original = train.build_model(cfg).eval()
    torch.manual_seed(0)
    model = SpeakerFilter(cfg).eval()
    batch['v'][0, 0].zero_()
    out = model(batch)
    assert torch.equal(original(batch)['logits'], out['logits'])
    a, b = torch.rand(2,5,3), torch.rand(2,5,3)
    prev = torch.tensor([[-1,-1,0,2,3],[-1,0,1,2,3]])
    ref = b.clone()
    for i in range(2):
        for j in range(5):
            if prev[i,j] >= 0:
                ref[i,j] += a[i,j]*ref[i,prev[i,j]]
    torch.testing.assert_close(recurrence(a,b,prev),ref)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        out = model(batch)
        loss = state_loss(out,batch['labels'],.3)['loss']
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
    assert model.correction.weight.abs().sum() > 0
    out = model(batch)
    t = out['has_prior'][0].nonzero()[0].item()
    for key in 'tav':
        batch[key][:,t:] = torch.randn_like(batch[key][:,t:])
    changed = model(batch)
    torch.testing.assert_close(out['prior_logits'][:,:t+1], changed['prior_logits'][:,:t+1])
    torch.testing.assert_close(out['logits'][:,:t], changed['logits'][:,:t])
    assert not out['logits'][~batch['umask']].any()
    print('passed', cfg.dataset, t)


def run(mode, ds, seed):
    key = f'{ds}_O2_seed{seed}'
    base = Path('base') / key
    dest = Path('runs') / key
    cfg = read(base/'config.json')
    args = cfg['training']
    for name, digest in cfg['source_sha256'].items():
        assert hashlib.sha256((Path('code/dialogue_mixer')/name).read_bytes()).hexdigest() == digest
    with open(args['pickle'],'rb') as stream:
        digest = hashlib.sha256()
        for part in iter(lambda: stream.read(1<<20),b''):
            digest.update(part)
    assert digest.hexdigest() == cfg['pickle_sha256']
    config = train.MixerConfig(**cfg['model'])
    if mode == 'train':
        train.build_model = SpeakerFilter
        train.dialogue_loss = state_loss
        train.run_training(argparse.Namespace(**{**args, 'output':str(dest.resolve()),
            'state_width':WIDTH,'forecast_weight':PRIOR_WEIGHT}), config)
        return
    data = train.CSSDialogueDataset(args['pickle'], ds, 'train' if mode=='check' else 'test')
    if mode=='check':
        check(config,train.collate_dialogues([data[i] for i in range(5)]))
        return
    from verify import replay
    replay(data, cfg, dest, base, config)


if __name__ == '__main__':
    for seed in sys.argv[3:]:
        run(sys.argv[1],sys.argv[2],int(seed))
