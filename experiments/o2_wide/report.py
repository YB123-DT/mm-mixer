from pathlib import Path
import json,csv,numpy as np
root=Path('results/o2_wide')
def read(p):
    return json.loads(p.read_text())
def hist(p):
    h=read(p/'history.json')
    assert len(h)==100 and np.isfinite([r['train_loss'] for r in h]).all()
    return np.array([r['weighted_f1'] for r in h])*100
rows=[]
for s in (0,1,42):
    key=f'iemocap_O2_seed{s}'
    base=root.parent/'dialogue_css_block_order_20261211/runs'/key
    ref=read(base/'config.json')
    x=hist(base)
    for mode in ('O2','dense','shuffle','history'):
        p=base if mode=='O2' else root/'runs'/(mode+'-'+key)
        cfg=read(p/'config.json')
        for k in ('model','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert ref[k]==cfg[k]
        for k,v in ref['training'].items():
            if k!='output':
                assert v==cfg['training'][k]
        if mode!='O2':
            assert read(p/'status.json')['state']=='complete' and read(p/'verify.json')['reloaded']
        y=hist(p)
        assert read(p/'best_test_metrics.json')['epoch']==y.argmax()+1
        rows.append(dict(mode=mode,seed=s,epoch=y.argmax()+1,peak=y.max(),delta=y.max()-x.max(),
                         at_o2=y[x.argmax()],tail=y[-10:].mean(),avg_delta=(y-x).mean()))
with (root/'scores.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for mode in ('O2','dense','shuffle','history'):
    print(mode,np.mean([[r[k] for k in list(r)[3:]] for r in rows if r['mode']==mode],0))
a=list(csv.DictReader((root/'probe.csv').open()))
assert len(a)==42
for mode,act in sorted(set((r['mode'],r['action']) for r in a)):
    g=[r for r in a if r['mode']==mode and r['action']==act]
    assert len(g)==3
    print(mode,act,np.round([float(r['delta']) for r in g],3),np.mean([float(r['delta']) for r in g]),sum(int(r['flips']) for r in g))
light=root.parent/'o2_hirelocal'
combined=[]
for mode in ('O2','hire','localglobal','dense','shuffle','history'):
    folder=light if mode in ('hire','localglobal') else root
    scores=[r for r in csv.DictReader((folder/'scores.csv').open()) if r['mode']==mode]
    probe=[r for r in csv.DictReader((folder/'probe.csv').open()) if r['mode']==mode and r['action']=='all']
    assert len(scores)==3 and (mode=='O2' or len(probe)==3)
    def values(k):
        return np.array([float(r[k]) for r in scores])
    train=[]
    for s in (0,1,42):
        key=f'iemocap_O2_seed{s}'
        p=folder/'runs'/(mode+'-'+key) if mode!='O2' else root.parent/'dialogue_css_block_order_20261211/runs'/key
        train.append([r['train_loss'] for r in read(p/'history.json')])
    combined.append(dict(mode=mode,params=read(p/'config.json')['parameter_count'],peak=values('peak').mean(),sd=values('peak').std(ddof=1),at_o2=values('at_o2').mean(),tail=values('tail').mean(),loss30=np.mean(train,axis=0)[29],loss100=np.mean(train,axis=0)[99],off_delta=np.mean([float(r['delta']) for r in probe]) if probe else '',flips=sum(int(r['flips']) for r in probe)))
with (root/'combined.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=combined[0],lineterminator='\n')
    w.writeheader()
    w.writerows(combined)
