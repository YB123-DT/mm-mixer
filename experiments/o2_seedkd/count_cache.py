"""Pool verified MELD training probabilities; never use test samples as targets."""
from pathlib import Path
import json
import torch
import kd

GROUPS = dict(P01=(0,1), P02=(0,42), P12=(1,42), T3=kd.SEEDS,
              Q43=(0,1,42,43), Q44=(0,1,42,44), T5=(0,1,42,43,44))


def prepare():
    pools, hashes = {}, {}
    ref = kd.setup('meld',0)
    assert not set(ref['train_dialogue_ids']).intersection(ref['test_dialogue_ids'])
    for s in GROUPS['T5']:
        key = f'meld_O2_seed{s}'
        cfg = kd.setup('meld',s)
        for k in ('model','classes','test_dialogue_ids','train_dialogue_ids','source_sha256','pickle_sha256'):
            assert cfg[k] == ref[k]
        for k,v in ref['training'].items():
            if k not in ('seed','output'):
                assert cfg['training'][k] == v
        assert cfg['training']['seed'] == s
        hashes[s] = kd.digest(Path('base')/key/'best_test.pt')
        p = Path(f's{s}/meld.pt')
        meta = kd.read(p.with_suffix('.json'))
        assert meta['teachers']=={str(s):hashes[s]} and meta['cache']==kd.digest(p)
        pools[s] = torch.load(p,map_location='cpu',weights_only=False)
        assert list(pools[s])==ref['train_dialogue_ids']
    original = torch.load('source/multi/meld.pt',map_location='cpu',weights_only=False)
    for name, subset in GROUPS.items():
        bank = {}
        for key in ref['train_dialogue_ids']:
            pred, labels = zip(*(pools[s][key] for s in subset))
            assert all(torch.equal(y, original[key][1]) for y in labels)
            q = torch.stack(pred).mean(0)
            torch.testing.assert_close(q.sum(1),torch.ones(len(q)))
            if name=='T3':
                torch.testing.assert_close(q,original[key][0])
            bank[key] = q, labels[0]
        if name=='T3':
            continue
        d=Path(name)
        (d/'runs').mkdir(parents=True)
        for src in ('code','base','source_commit.txt'):
            (d/src).symlink_to('../'+src)
        torch.save(bank,d/'meld.pt')
        (d/'meld.json').write_text(json.dumps(dict(teachers={s:hashes[s] for s in subset},
                                                    cache=kd.digest(d/'meld.pt'))))
    print('verified')


if __name__=='__main__':
    torch.set_num_threads(1)
    prepare()
