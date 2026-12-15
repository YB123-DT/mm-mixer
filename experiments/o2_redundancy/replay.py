"""Run per dataset and teacher on biggpu. Predictions stay private."""
from pathlib import Path
import os
import sys
import torch
import numpy as np
from experiments.o2_seedkd import views

ROOT = Path.cwd()
BASE = ROOT.parent
CSS = BASE/'O2_KDHigh_20261213'
M3 = BASE/'O2_M3ED_20261213'


@torch.inference_mode()
def replay(ds, seed):
    i = views.SEEDS.index(seed)
    if ds.startswith('f'):
        from experiments.o2_m3ed import run
        cfg = views.read(M3/ds/'config.json')
        folder = M3/ds/f'ce_{seed}'
        path = folder/'best.pt'
        record = views.read(folder/'metrics.json')
        assert record['seed'] == seed and record['selection']=='val_wf1'
        assert record['epoch']==1+np.argmax([v['wf1'] for v in record['val']])
        epoch, score = record['epoch'], record['test']['wf1']
        net = run.O2('m3ed_is10' if ds=='f1' else 'm3ed')
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        raw = Path('/data2/yb/datasets/M3ED/official')
        data = run.load(raw,raw/cfg['pickle'])
        def loader(split):
            for _,b in run.batches(data[split],'cpu'):
                yield dict(b,labels=b['y'])
    else:
        os.chdir(CSS/ds)
        sys.path[:0] = [str(Path.cwd()/'code'),str(Path.cwd())]
        import kd
        cfg = kd.setup(ds,seed)
        path = Path('base')/f'{ds}_O2_seed{seed}'/'best_test.pt'
        net = kd.reload_model(cfg,path)
        r = kd.read(path.parent/'best_test_metrics.json')
        epoch, score = r['epoch'], 100*r['weighted_f1']
        def loader(split):
            return kd.loader(cfg,split)
    digest = views.digest(path)
    if ds not in ('f2','f3'):
        ref = views.read(BASE/'O2_KDViews_20261214'/f'{ds}.json')
        assert ref['checkpoints'][i] == dict(sha256=digest,epoch=epoch)
    net.eval()
    for split in ('test','train'):
        parts, labels, lengths = [], [], []
        for b in loader(split):
            mask=b['umask'].bool()
            labels.append(b['labels'][mask])
            lengths.extend(mask.sum(1).tolist())
            rows=[]
            for m in ('','t','a','v'):
                x=dict(b)
                if m:
                    x[m]=torch.zeros_like(b[m])
                    x.pop('physical_available',None)
                z=net(x)
                if isinstance(z,dict):
                    z=z['logits']
                rows.append(z[mask].softmax(-1))
            parts.append(torch.stack(rows,1))
        p=torch.cat(parts).numpy()
        y=torch.cat(labels).numpy()
        assert np.isfinite(p).all() and len(y)==sum(lengths)
        if split=='test':
            np.testing.assert_allclose(views.wf(y,p[:,0].argmax(-1)),score,atol=1e-6)
            if ds not in ('f2','f3'):
                flips=(p[:,1:].argmax(-1)!=p[:,0:1].argmax(-1)).mean(0)*100
                np.testing.assert_allclose(flips,ref['teacher']['flip_tav'][i],atol=1e-6)
        np.savez(ROOT/f'{ds}_{seed}_{split}.npz',p=p,y=y,lengths=lengths,epoch=epoch,digest=digest)
        print(ds,seed,split,len(y),epoch,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    replay(sys.argv[1],int(sys.argv[2]))
