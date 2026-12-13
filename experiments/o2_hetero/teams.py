"""Assemble MELD targets from frozen teachers. Run from experiment root."""
import json
import os
import sys
from pathlib import Path

import torch
import kd


def prepare(team):
    cfg = kd.setup('meld',0)
    ids = cfg['train_dialogue_ids']
    assert not set(ids) & set(cfg['test_dialogue_ids'])
    groups = {'A':['source/s0','css','sdt'], 'B':['source/s0','css','cdcp'],
              'C':['css','sdt','cdcp']}
    sources = groups.get(team,['source/'+team])
    ref = torch.load('source/s0/meld.pt',map_location='cpu',weights_only=False)
    banks, teachers = [], {}
    for src in sources:
        p = Path(src)/'meld.pt'
        meta = kd.read(p.with_suffix('.json'))
        assert kd.digest(p)==meta['cache']
        bank = torch.load(p,map_location='cpu',weights_only=False)
        assert set(bank)==set(ids)
        for k in ids:
            assert torch.equal(bank[k][1],ref[k][1])
        banks.append(torch.cat([bank[k][0] for k in ids]))
        teachers[src]=meta['teachers']
    probs = torch.stack(banks).mean(0)
    assert probs.shape==(11098,7) and probs.min()>=0
    torch.testing.assert_close(probs.sum(-1),torch.ones(len(probs)))
    folder = Path(team)
    (folder/'runs').mkdir(parents=True)
    for key in ['base','code','source_commit.txt']:
        (folder/key).symlink_to('../'+key)
    parts = probs.split([len(ref[k][1]) for k in ids])
    torch.save({k:(v.clone(),ref[k][1]) for k,v in zip(ids,parts)},folder/'meld.pt')
    info = dict(teachers=teachers,cache=kd.digest(folder/'meld.pt'),alpha=1.,temperature=1.)
    (folder/'meld.json').write_text(json.dumps(info))


if __name__=='__main__':
    torch.set_num_threads(1)
    action,team,seed = sys.argv[1:]
    kd.ALPHA = 1.
    if action=='prepare':
        prepare(team)
        action='check'
    os.chdir(team)
    kd.run(action,'meld',int(seed))
