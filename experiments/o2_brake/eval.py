"""Replay frozen endpoints. No fitting or selection."""
import csv
from pathlib import Path
import torch
from sklearn.metrics import f1_score
from experiments.o2_seedkd.axis_time import inputs, DS, IEM, BASE, batches, forward, kd
from .run import MODES, SEEDS, build, margin


@torch.inference_mode()
def evaluate():
    records = []
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = build(DS).to(device).eval()
    for split in ('test','train'):
        data = inputs(split)
        y = torch.cat([r[-1] for r in data.values()])
        ref = kd.read(Path('../O2_KDAsync_20261214')/f'{DS}_{split}.json')
        assert ref['n']==len(y)
        for i,seed in enumerate(SEEDS):
            base = BASE/(f'teacher_{seed}' if IEM else f'{DS}_0_{seed}')
            orig = kd.read(base/'config.json')
            if not IEM and "optimizer" not in orig:
                source = BASE/"experiments/o2_seedkd/cross_stage.py"
                assert "opt=torch.optim.AdamW(" in source.read_text()
                orig["optimizer"] = "AdamW"
            for pct,j in [(20,1),(100,4)]:
                epoch = pct if IEM else pct//2
                old = ref['runs'][i][j]
                assert old['seed']==seed and old['pct']==pct
                for mode in ('B0',*MODES):
                    if mode=='B0':
                        path = base/(('final.pt' if pct==100 else 'epoch20.pt') if IEM else f'{epoch}.pt')
                        assert kd.digest(path)==old['sha256']
                    else:
                        name = f'{DS}_{mode}_{seed}'
                        assert Path(name+'.exit').read_text()=='0'
                        cfg = kd.read(Path(name)/'config.json')
                        assert cfg['sha256']==orig['pickle_hash' if IEM else 'sha256']
                        for k in ('epochs','seed','lr','batch_size','weight_decay','optimizer','clip'):
                            assert cfg[k]==orig[k]
                        path = Path(name)/f'{epoch}.pt'
                    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
                    scores = {}
                    margins = []
                    for view in ('tav','a','tv'):
                        pred = []
                        h = []
                        if view=='tav':
                            hook = net.classifier.register_forward_pre_hook(lambda _,x:h.append(x[0]))
                        for _,b in batches(data,device):
                            for k in 'tav':
                                if k not in view:
                                    b[k]=torch.zeros_like(b[k])
                            mask = b['umask']
                            z = forward(net,b)[mask]
                            assert z.isfinite().all()
                            if view=='tav':
                                features = h.pop()[mask]
                                torch.testing.assert_close(net.classifier(features),z,atol=1e-4,rtol=1e-4)
                                margins.append(margin(features,net.classifier,z,b['y'][mask]).cpu())
                            pred.append(z.argmax(-1).cpu())
                        if view=='tav':
                            hook.remove()
                        scores[view] = 100*f1_score(y,torch.cat(pred),average='weighted')
                        if mode=='B0':
                            assert abs(scores[view]-old['scores'][view])<1e-5
                    values = torch.cat(margins).mean(0)
                    if mode=='B0':
                        torch.testing.assert_close(values,torch.tensor(old['signed_margin']),atol=1e-4,rtol=1e-4)
                    records.append(dict(dataset=DS,split=split,mode=mode,pct=pct,epoch=epoch,seed=seed,
                                        **scores,drop_a=scores['tav']-scores['tv'],
                                        **{'margin_'+k:float(v) for k,v in zip('tav',values)},
                                        checkpoint=kd.digest(path)))
                print(DS,split,seed,pct,flush=True)
    with open(DS+'.csv','w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


if __name__=='__main__':
    evaluate()
