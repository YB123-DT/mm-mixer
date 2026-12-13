"""Generation two: same seed sets and O2 training protocol as generation one."""
import os
import sys
from pathlib import Path

import kd

GROUPS = {'S0':(0,), 'S1':(1,), 'S42':(42,), 'T3':kd.SEEDS,
          'P01':(0,1), 'P02':(0,42), 'P12':(1,42)}


def train_seeds(group):
    return GROUPS[group] if group.startswith('S') else kd.SEEDS


def first(group, s):
    if group.startswith('S'):
        return Path(f'source/s{s}/runs')
    if group=='T3':
        return Path('source/multi/runs')
    return Path('pairs')/group/'runs'


def prepare(group):
    d = Path(group)
    (d/'base').mkdir(parents=True)
    (d/'runs').mkdir()
    for name in ['code','source_commit.txt']:
        (d/name).symlink_to('../'+name)
    for s in train_seeds(group):
        key = f'iemocap_O2_seed{s}'
        orig = Path('source/base')/key
        teacher = first(group,s)/key
        a,b = [kd.read(p/'config.json') for p in (orig,teacher)]
        for k in ('model','classes','source_sha256','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert a[k]==b[k]
        for k,v in a['training'].items():
            if k!='output':
                assert b['training'][k]==v
        assert b['training']['kd_alpha']==.3
        assert b['training']['kd_meta']['teachers']=={
            str(i):kd.digest(Path('source/base')/f'iemocap_O2_seed{i}'/'best_test.pt') for i in GROUPS[group]}
        assert not set(a['train_dialogue_ids']).intersection(a['test_dialogue_ids'])
        (d/'base'/key).symlink_to(teacher.resolve())
    os.chdir(d)
    kd.cache('iemocap', GROUPS[group])
    kd.run('check','iemocap',GROUPS[group][0])


if __name__=='__main__':
    kd.torch.set_num_threads(1)
    mode,group = sys.argv[1:3]
    if mode=='prepare':
        prepare(group)
    else:
        seed=int(sys.argv[3])
        assert seed in train_seeds(group)
        os.chdir(group)
        kd.run(mode,'iemocap',seed)
