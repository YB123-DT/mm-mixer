"""Audit scores and resample test dialogues jointly across all methods and seeds."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from conditional_report import collect, read
from experiments.o2_m3ed import run as m
from paired import score, kd


@torch.no_grad()
def evaluate(ds, runs, intervals, peak=False, matched=False, support=()):
    if ds in ('iemocap','meld'):
        base = Path('../O2_KDHigh_20261213')/ds
        cfg = read(base/f'base/{ds}_O2_seed0/config.json')
        labels = [y[u].numpy() for b in kd.loader(cfg,'test')
                  for y,u in zip(b['labels'],b['umask'])]
        assert len(labels)==len(cfg['test_dialogue_ids'])
        c = len(cfg['classes'])
    else:
        root = Path('/data2/yb/datasets/M3ED/official')
        rows = m.load(root,root/read(Path(f'f4_{support[0] if support else "K4"}_0/config.json'))['pickle'])['test']
        labels = [r[-1].numpy() for r in rows.values()]
        net = m.O2('m3ed').eval()
        c = 7
    y = np.concatenate(labels)
    starts = np.cumsum([0]+[len(r) for r in labels[:-1]])
    n = len(labels)
    weights = np.random.default_rng(20261214).multinomial(n,np.full(n,1/n),size=3000)
    scores = {}
    modes = ('K4','K6','K7') if matched else ('mean','K4','K5','K6')
    if support:
        modes = ('mean', *support)
    for mode in modes:
        matrices = []
        vals = []
        for s in kd.SEEDS:
            job = Path(f'{ds}_{mode}_{s}')
            stat = collect(ds,mode,s)
            match = ''
            if mode!='mean' and not support:
                meta = read(job/f'{ds}.json')
                match = meta['match_top_other']/meta['n']
            if ds in ('iemocap','meld'):
                folder = base/'T1_A1' if mode=='mean' else job
                p = read(folder/f'runs/{ds}_O2_seed{s}/best_test_predictions.json')
                assert np.array_equal(y,p['labels'])
                pred = np.array(p['predictions'])
                val = stat[1]
            else:
                folder = Path(f'../O2_M3ED_F4Peak_20261214/peak1.0_{s}') if mode=='mean' else job
                net.load_state_dict(torch.load(folder/('test_peak.pt' if peak else 'best.pt'),weights_only=True,map_location='cpu'))
                pred = np.concatenate([net(b)[b['umask']].argmax(-1).numpy() for _,b in m.batches(rows,'cpu')])
                val = stat[1] if peak else stat[-1]
            mat = np.add.reduceat(np.eye(c*c)[c*y+pred],starts,axis=0)
            np.testing.assert_allclose(score(mat.sum(0).reshape(1,c,c)),val,atol=1e-6)
            matrices.append(mat)
            vals.append(val)
            if not peak:
                audit = []
                if matched:
                    audit = [meta.get(k,'') for k in ('mean_gap','max_gap','mass_changed','mass_tv')]
                runs.writerow([ds,mode,s,*stat,match,*audit])
        cm = np.stack(matrices,axis=1).reshape(n,-1)
        scores[mode] = score((weights@cm).reshape(-1,3,c,c)),np.array(vals)
        print(ds,mode,np.round(vals,3),np.mean(vals),np.std(vals,ddof=1),flush=True)
    pairs = [('K4','K7'),('K7','K6')] if matched else [('K4','K6'),('K4','K5'),('K6','K5'),('K4','mean')]
    if support:
        pairs = [(a,'mean') for a in support]
        pairs.extend((a,b) for a,b in [('identity','amount'),('identity','votes'),('identity','permute'),
                                     ('return','directed'),('return','flat'),('return','centroid'),
                                     ('return','cehalf'),('centroid','cehalf'),('peer','centroid'),
                                     ('identity','unaligned'),('identity','randomize'),
                                     ('identity','classonly'),('identity','equal'),('identity','human'),
                                     ('panel','human'),('panelfull','human'),('panelid','human'),
                                     ('panelid','panel'),('panelcross','identity'),('panelmix','panel'),
                                     ('joint','reverse'),('joint','reassign'),('joint','unanimous'),
                                     ('joint','identity'),('joint','human'),('unanimous','human'),
                                     ('unanimous','identity'),('six','allvotes'),('allvotes','human'),
                                     ('clearonly','identity'),('clearonly','clearrandom'),
                                     ('clearonly','clearmean'),('unanimous','clearonly'),
                                     ('clearonly','human'),('clearmean','human'),
                                     ('skill','human'),('skill','identity'),('skill','unanimous'),
                                     ('skill','clearonly'),('skill','skillshuffle'),('skill','skillshare')]
                     if a in support and b in support)
    for a,b in pairs:
        lo,hi = np.percentile(scores[a][0]-scores[b][0],[2.5,97.5])
        delta = scores[a][1]-scores[b][1]
        intervals.writerow([ds+'_peak' if peak else ds,a,b,n,*delta,delta.mean(),lo,hi])
        print(ds,a,b,delta.mean(),lo,hi,flush=True)


if __name__=='__main__':
    matched = sys.argv[1:]==['matched']
    support = sys.argv[2:] if sys.argv[1:2]==['support'] else ()
    prefix = 'support' if support else 'matched' if matched else 'shuffle'
    with open(prefix+'.csv','w') as f, open(prefix+'_paired.csv','w') as g:
        runs,intervals = [csv.writer(h,lineterminator='\n') for h in (f,g)]
        runs.writerow('dataset mode seed peak_epoch peak_wf1 peak_acc val_epoch val_selected_wf1 match_fraction'.split() +
                      ('mean_gap max_gap mass_changed mass_tv'.split() if matched else []))
        intervals.writerow('dataset a b dialogues seed0 seed1 seed42 mean low high'.split())
        for ds in ('iemocap','f4'):
            evaluate(ds,runs,intervals,matched=matched,support=support)
        evaluate('f4',runs,intervals,peak=True,matched=matched,support=support)
        if support and all(Path(f'meld_{mode}_0').is_dir() for mode in support):
            evaluate('meld',runs,intervals,support=support)
