"""CPU checkpoint replay with isolated state-branch controls."""
import json
import torch
from dialogue_mixer import train
from speaker_state import SpeakerFilter, previous_indices


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def replay(data, cfg, dest, base, config):
    meta = read(dest/'config.json')
    for k in ('train_dialogue_ids', 'test_dialogue_ids','source_sha256','pickle_sha256','model'):
        assert meta[k] == cfg[k]
    assert cfg['test_dialogue_ids'] == data.dialogue_ids
    for k, v in cfg['training'].items():
        if k != 'output':
            assert meta['training'][k] == v
    history = read(dest/'history.json')
    assert len(history) == cfg['training']['epochs'] == read(dest/'status.json')['epochs']
    ckpt = torch.load(dest/'best_test.pt', map_location='cpu', weights_only=False)
    assert ckpt['epoch'] == max(history, key=lambda r: r['weighted_f1'])['epoch']
    model = SpeakerFilter(config).eval()
    model.load_state_dict(ckpt['model'], strict=True)
    loader = train.DataLoader(data,batch_size=cfg['training']['batch_size'],collate_fn=train.collate_dialogues)
    ref = read(dest/'best_test_predictions.json')
    assert ref['labels'] == read(base/'best_test_predictions.json')['labels']
    values = {k:[] for k in ('full','no_events','no_correction','prior','prior_no_events',
                              'repeat','has','between')}
    for batch in loader:
        valid = batch['umask']
        p = previous_indices(batch['qmask'],valid)
        model.ignore_events = False
        out = model(batch)
        model.ignore_events = True
        blind = model(batch)
        raw = model.classifier(out['fused'])
        has = out['has_prior']
        between = has & ((torch.arange(p.size(1))-p)>1)
        assert torch.equal(raw[valid & ~has],out['logits'][valid & ~has])
        for k, z in [('full',out['logits']),('no_events',blind['logits']),
                     ('no_correction',raw),('prior',out['prior_logits']),
                     ('prior_no_events',blind['prior_logits'])]:
            assert torch.isfinite(z).all()
            values[k].extend(z.argmax(-1)[valid].tolist())
        repeat = out['logits'].argmax(-1).gather(1,p.clamp_min(0))
        for k,z in [('repeat',repeat),('has',has),('between',between)]:
            values[k].extend(z[valid].tolist())
    assert values['full'] == ref['predictions']
    (dest/'audit.json').write_text(json.dumps(values))
    print(dest, ckpt['epoch'], 'verified',flush=True)
