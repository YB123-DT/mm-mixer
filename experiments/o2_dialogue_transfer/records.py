"""Verified splits, features and archived teacher pools. Run in a fresh server snapshot."""
from pathlib import Path
import hashlib
import json

import torch
from torch.utils.data import DataLoader
from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
from experiments.o2_architecture.model import O2
from experiments.o2_m3ed import run as zh

ROOT = Path.cwd()
PARENT = ROOT.parent
SEEDS = (0, 1, 42)
MELD = PARENT/'O2_LOMOStudents_20261216/meldB_tav'
IEMO = PARENT/'O2_Spec1218'
M3 = PARENT/'O2_M3ED_20261213'
EN = PARENT/'O2_KDHigh_20261213'
FOLDER = Path('/data2/yb/datasets/M3ED/official')
ARCH = dict(f1='m3ed_is10', f4='m3ed', iemocap='iemocap', meld='meld')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_data(ds, protocol, *, final=False):
    assert ds in ARCH and protocol in ('dev', 'legacy', 'cv1', 'cv2', 'cv3')
    if ds.startswith('f'):
        assert protocol == 'dev'
        config = read(M3/ds/'config.json')
        path = FOLDER/config['pickle']
        assert sha(path) == config['sha256']
        parts = zh.load(FOLDER, path)
        return (parts['train'], parts['val'], parts['test'] if final else None,
                dict(sha256=config['sha256'], source=str(path), selection='official_val'))
    config = read(EN/ds/'base'/f'{ds}_O2_seed0/config.json')
    path = config['training']['pickle']
    assert sha(path) == config['pickle_sha256']
    train, test = [config[p+'_dialogue_ids'] for p in ('train', 'test')]
    if protocol == 'legacy':
        fit, dev, name = train, test, 'exploratory_test_peak'
        assert not final
    elif ds == 'iemocap':
        fold = 4 if protocol == 'dev' else int(protocol[-1])
        prefix = f'Ses0{fold}'
        fit = [k for k in train if not k.startswith(prefix)]
        dev = [k for k in train if k.startswith(prefix)]
        name = prefix
    else:
        assert protocol == 'dev'
        split = read(MELD/'split.json')
        fit, dev = split['fit'], split['selection']
        assert len(fit) == 1038 and len(dev) == 114
        name = 'official_dev'
    assert not set(fit) & set(dev)
    if protocol != 'legacy':
        assert set(fit+dev) == set(train) and not set(fit+dev) & set(test)

    def rows(keys):
        d = CSSDialogueDataset(path, ds, 'train', dialogue_ids=keys)
        assert d.dialogue_ids == keys
        return {x['dialogue_id']: tuple(x[k] for k in ('t', 'a', 'v', 'qmask', 'labels')) for x in d}

    return rows(fit), rows(dev), rows(test) if final else None, dict(
        sha256=config['pickle_sha256'], source=path, selection=name)


def batches(rows, device, shuffle=False, ds='iemocap'):
    if ds.startswith('f'):
        yield from zh.batches(rows, device, shuffle)
        return
    fields = ('t','a','v','qmask','labels')
    items = [dict(zip(fields, vs), dialogue_id=k) for k,vs in rows.items()]
    for b in DataLoader(items, batch_size=32, shuffle=shuffle, collate_fn=collate_dialogues):
        keys = b.pop('dialogue_ids')
        b['y'] = b.pop('labels')
        yield keys, {k:v.to(device) for k,v in b.items()}


def path_for(ds, protocol, seed):
    if ds.startswith('f'):
        return M3/ds/f'ce_{seed}/best.pt'
    if protocol == 'legacy':
        return EN/ds/'base'/f'{ds}_O2_seed{seed}/best_test.pt'
    if ds == 'iemocap':
        if protocol == 'dev':
            return IEMO/f'teacher_0_{seed}/best_dev.pt'
        return PARENT/'MM_Mixer_O2General_20261212/runs'/f'baseline-Ses0{protocol[-1]}-iemocap_O2_seed{seed}/best_dev.pt'
    return MELD/'fit/best_test.pt' if seed == 42 else ROOT/f'meld_teacher_{seed}/best_dev.pt'


def load_teacher(ds, protocol, seed, train, dev):
    path = path_for(ds, protocol, seed)
    state = torch.load(path, map_location='cpu', weights_only=False)
    if ds.startswith('f'):
        meta = read(path.parent/'metrics.json')
        assert meta['seed'] == seed
    else:
        meta = state['config']
        assert meta['training']['seed'] == seed
        assert meta['train_dialogue_ids'] == list(train)
        assert meta.get('dev_dialogue_ids',meta.get('test_dialogue_ids')) == list(dev)
        assert meta['model']['causal'] and meta['model']['block_order'] == 'O2'
        state = state['model']
    net = O2(ARCH[ds])
    net.load_state_dict(state, strict=True)
    return net.eval(), dict(seed=seed, checkpoint=str(path), sha256=sha(path))
