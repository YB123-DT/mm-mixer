"""Open test only for the fixed baseline and the locked Dev winner."""
from pathlib import Path
import json
import torch
from data import src,read,tr,kd,train,dev,loader

grid=read(Path('grid.json'))
sweep=read(Path('kd.json'))
confirmed=read(Path('confirm.json'))
assert len(grid)==13 and len(sweep)==12
cfgkey=lambda r:(r['lr'],r['dropout'],r['alpha'],r['T'])
assert all(cfgkey(r)[:2]==cfgkey(grid[0])[:2] for r in sweep)
baseline=(6.25e-5,.4,1.,1.)
winner=cfgkey(sweep[0])
assert {(cfgkey(r),r['seed']) for r in confirmed}=={(c,s) for c in [baseline,winner] for s in (0,1,42)}
report=[]
for r in confirmed:
    seed=r['seed']
    dest=Path(r['tag'])/'runs'/f'meld_O2_seed{seed}'
    cfg=read(dest/'config.json')
    assert cfg['train_dialogue_ids']==train and cfg['test_dialogue_ids']==dev
    assert cfgkey(r)==(cfg['training']['lr'],cfg['model']['dropout'],cfg['training']['kd_alpha'],cfg['training']['kd_meta']['temperature'])
    assert r['ck']==kd.digest(dest/'best_test.pt')
    model=kd.reload_model(cfg,dest/'best_test.pt')
    real=read(src/f'base/meld_O2_seed{seed}/config.json')
    ids=real['test_dialogue_ids']
    assert len(ids)==280 and set(ids).isdisjoint(train+dev)
    with torch.no_grad():
        result=tr.evaluate(model,loader(real,ids),'cpu')
    assert len(result['labels'])==2610
    row=dict(**r,method='original' if cfgkey(r)==baseline else 'tuned',test_wf1=100*result['weighted_f1'],
             test_acc=100*result['accuracy'],test_macro=100*result['macro_f1'],test_classes=[100*x for x in result['class_f1']])
    print(row['method'],seed,r['epoch'],r['wf1'],row['test_wf1'],flush=True)
    report.append(row)
Path('test.json').write_text(json.dumps(report,indent=2)+'\n')
