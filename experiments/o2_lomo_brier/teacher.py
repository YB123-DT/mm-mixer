"""Fit a single reduced-data teacher and export true-class probabilities on untouched dialogues."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

root = Path.cwd()
base = root.parent
sys.path.insert(0, str(base/'O2_ThreeViews_20261215'))
from three import mask_net, digest, RAW

ds, view = sys.argv[1:3]
by_show = sys.argv[3:] == ['show']
assert not by_show or ds.startswith('f')
assert view in ('tav','tv','ta','av') and ds in ('iemocap','meldA','meldB','f1','f4')
torch.set_num_threads(1)
torch.zeros(1, device='cuda').cpu()
job = root / (('show_' if by_show else '') + f'{ds}_{view}')
job.mkdir()
seed = 42


def split(ids):
    if by_show:
        shows = sorted((RAW/'movie_list_train.txt').read_text().split())
        assert len(shows)==38 and set(shows)=={k.rsplit('_',1)[0] for k in ids}
        random.Random(seed).shuffle(shows)
        return [[k for k in ids if k.rsplit('_',1)[0] in group]
                for group in (shows[12:], shows[8:12], shows[:8])]
    keys = list(ids)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = round(len(ids)*.1)
    hold = set(keys[:2*n]) if ds!='iemocap' else {i for i in ids if i.startswith('Ses04')}
    val = set([i for i in keys if i not in hold][:n])
    return [[i for i in ids if i not in hold|val], [i for i in ids if i in val],
            [i for i in ids if i in hold]]


def masked(net):
    return net if view=='tav' else mask_net(net,view)


def record():
    assert len(set(train+val+hold))==len(train+val+hold)==len(pool)
    assert set(train+val+hold)==set(pool)
    info=dict(ds=ds,view=view,seed=seed,fit=train,selection=val,calibration=hold,
              selection_rule='internal_selection_wf1',gpu=os.environ['CUDA_VISIBLE_DEVICES'],
              torch=torch.__version__,pid=os.getpid(),feature_hash=h,source=digest(__file__))
    (job/'split.json').write_text(json.dumps(info))


if ds.startswith('f'):
    from experiments.o2_m3ed import run
    cfg=json.loads((base/'O2_M3ED_20261213'/ds/'config.json').read_text())
    h=digest(RAW/cfg['pickle'])
    assert h==cfg['sha256']
    rows=run.load(RAW,RAW/cfg['pickle'])['train']
    pool=list(rows)
    train,val,hold=split(pool)
    record()
    (job/'config.json').write_text(json.dumps(cfg))
    create=run.O2
    run.O2=lambda name:masked(create(name))
    subset=lambda keys:{k:rows[k] for k in keys}
    net=run.fit(dict(train=subset(train),val=subset(val)),None,seed,'cuda',cfg['epochs'],job,
                lr=cfg['lr'],dropout=cfg['dropout'],batch_size=cfg['batch_size'],evaluate_test=False)
    epoch=json.loads((job/'metrics.json').read_text())['epoch']
    pred=run.cache([net.cpu()],subset(hold),'cpu')
    assert list(pred)==hold
    probs=torch.cat(list(pred.values()),1)[0]
    labels=[rows[k][-1] for k in hold]
    ck=job/'best.pt'
else:
    name='iemocap' if ds=='iemocap' else 'meld'
    archive=base/'O2_KDHigh_20261213'/name
    os.chdir(archive)
    sys.path[:0]=[str(archive/'code'),str(archive)]
    import kd
    tr=kd.train
    cfg=kd.setup(name,seed)
    h=cfg['pickle_sha256']
    pool=cfg['train_dialogue_ids']
    if name=='meld':
        data=tr.CSSDialogueDataset(cfg['training']['pickle'],name,'train')
        with open(base/'MELD/Dataset/Data/dev_sent_emo.csv') as f:
            rows=list(csv.DictReader(f))
        dev={int(r['Dialogue_ID'])+1039 for r in rows}
        assert len(dev)==114 and dev<=set(pool) and sum(len(data.labels[k]) for k in dev)==len(rows)==1109
        for k in dev:
            assert list(data.labels[k])==['neutral surprise fear sadness joy disgust anger'.split().index(r['Emotion'])
                                         for r in rows if int(r['Dialogue_ID'])+1039==k]
        main=[k for k in pool if k not in dev]
        train,val,hold=split(main)
        if ds=='meldA':
            train.extend(k for k in pool if k in dev)
        else:
            pool=main
    else:
        assert {k[:5] for k in pool}=={'Ses01','Ses02','Ses03','Ses04'}
        train,val,hold=split(pool)
    assert not set(pool)&set(cfg['test_dialogue_ids'])
    record()
    args=argparse.Namespace(**cfg['training'])
    args.train_ids,args.test_ids,args.output=train,val,str(job/'fit')
    build=tr.build_model
    tr.build_model=lambda config:masked(build(config))
    tr.run_training(args,tr.MixerConfig(**cfg['model']))
    ck=job/'fit/best_test.pt'
    net=kd.reload_model(cfg,ck)
    def loader(keys):
        dataset=tr.CSSDialogueDataset(args.pickle,name,'train',dialogue_ids=keys)
        return tr.DataLoader(dataset,batch_size=32,collate_fn=tr.collate_dialogues)
    assert tr.evaluate(net,loader(val),'cpu')==kd.read(ck.parent/'best_test_predictions.json')
    epoch=kd.read(ck.parent/'best_test_metrics.json')['epoch']
    keys,labels,parts=[],[],[]
    with torch.no_grad():
        for b in loader(hold):
            keys.extend(b['dialogue_ids'])
            labels.extend(y[v] for y,v in zip(b['labels'],b['umask']))
            parts.append(net(b)['logits'][b['umask']].softmax(-1))
    assert keys==hold
    probs=torch.cat(parts)
y=torch.cat(labels)
torch.testing.assert_close(probs.sum(1),torch.ones(len(y)))
assert probs.min()>=0
np.savez(job/'private.npz',y=y.numpy(),lengths=list(map(len,labels)),p=probs[torch.arange(len(y)),y].numpy())
(job/'verified.json').write_text(json.dumps(dict(epoch=epoch,checkpoint=digest(ck),n=len(y))))
