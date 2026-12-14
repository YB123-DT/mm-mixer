"""Reload every fixed endpoint, including the 15 reused checkpoints."""
from pathlib import Path
import csv
import numpy as np
import torch
from sklearn.metrics import f1_score
from .axis_time import inputs, DS, IEM, SEEDS, model, kd, BASE, batches, forward


@torch.inference_mode()
def report():
    rows = inputs('test')
    y = torch.cat([v[-1] for v in rows.values()]).numpy()
    data = list(batches(rows,'cpu'))
    saved = kd.read(BASE/('results.json' if IEM else DS+'_results.json'))
    refs = saved['evaluation']['kd100' if IEM else 'kd50']['runs']
    stats = []
    for mode in ('R0','R1','R2','R3'):
        root = BASE if mode=='R0' else Path('.')
        key = mode
        if IEM and mode=='R1':
            root,key = Path('../O2_KDFinalRank_20261214'),'finalRank'
        if mode=='R0':
            key = 'kd100' if IEM else '50'
        prefix = key if IEM else f'{DS}_{key}'
        target_hash = kd.digest(root/(prefix+'.pt'))
        for i,seed in enumerate(SEEDS):
            folder = root/f'{prefix}_{seed}'
            cfg = kd.read(folder/'config.json')
            assert cfg['selection']=='last' and cfg['seed']==seed
            assert cfg['epochs']==(100 if IEM else 50)
            assert cfg['targets' if IEM else 'target_hash']==target_hash
            if mode=='R0':
                baseline = cfg
            for k in ('batch_size','optimizer','lr','weight_decay','scheduler','clip','model','pickle_hash','sha256'):
                assert cfg.get(k)==baseline.get(k)
            path = folder/('final.pt' if IEM else '50.pt')
            net = kd.train.build_model(kd.train.MixerConfig(**cfg['model'])) if IEM else model(DS)
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            net.eval()
            z = torch.cat([forward(net,b)[b['umask']] for _,b in data])
            assert torch.isfinite(z).all()
            pred = z.argmax(-1).numpy()
            scores = 100*f1_score(y,pred,average='weighted')
            if mode=='R0':
                assert abs(scores-100*refs[i]['weighted_f1']) < 1e-6
            stats.append(dict(dataset=DS,mode=mode,seed=seed,wf1=scores,
                              accuracy=100*np.mean(pred==y),macro=100*f1_score(y,pred,average='macro'),
                              target_hash=target_hash,checkpoint=kd.digest(path)))
        print(DS,mode,[round(r['wf1'],3) for r in stats[-3:]],flush=True)
    with open(f'{DS}_scores.csv','w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(stats)


if __name__=='__main__':
    report()
