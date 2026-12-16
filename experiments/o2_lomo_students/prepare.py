"""Use frozen calibration weights for paired full and true-mass targets."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import torch
from simplex import solve,views

root=Path.cwd()
base=root.parent
archive=base/'O2_ThreeViews_20261215'
sys.path.insert(0,str(archive))
from three import mask_net, digest, RAW
torch.set_num_threads(1)
read=lambda p:json.loads(p.read_text())
load=lambda p:torch.load(p,map_location='cpu',weights_only=False)

def calibration():
    audit=read(base/'O2_LOMOBrier_20261216/weights.json')
    weights={ds:audit[ds]['weights'] for ds in ('iemocap','meldA')}
    for row in csv.DictReader(open('simplex.csv')):
        if row['dataset'].startswith('f') and row['metric']=='brier':
            weights[row['dataset']]=[float(row[v]) for v in views]
    x=[]
    for v in views:
        d=root/f'meldB_{v}'
        assert (d/'verified.json').exists()
        s=read(d/'split.json')
        assert s['selection']==s['calibration'] and not set(s['fit'])&set(s['selection'])
        f=np.load(d/'private.npz')
        if x:
            assert keys==s['calibration'] and np.array_equal(f['y'],y) and np.array_equal(lens,f['lengths'])
        keys,y,lens=s['calibration'],f['y'],f['lengths']
        assert len(y)==1109 and len(keys)==114
        x.append(f['p'])
    w,loss,gap=solve(np.stack(x,1).astype(float),'brier')
    weights['meldB']=w.tolist()
    print(weights,loss,gap,flush=True)
    Path('weights.json').write_text(json.dumps(weights,indent=2))

@torch.no_grad()
def prepare(ds):
    m3=ds.startswith('f')
    hashes={}
    if m3:
        from experiments.o2_m3ed import run
        cfg=read(base/'O2_M3ED_20261213'/ds/'config.json')
        rows=run.load(RAW,RAW/cfg['pickle'])['train']
        keys=list(rows)
        labels=[r[-1] for r in rows.values()]
        old=base/'O2_ViewTransfer_20261215'
        spec=read(old/f'{ds}.json')
        bank=load(old/f'{ds}.pt')
        assert list(bank)==keys
        p=torch.cat(list(bank.values()),1)
        import hashlib
        assert hashlib.sha256(p.numpy().tobytes()).hexdigest()==spec['tav']['probs']
        tav=p.mean(0)
        hashes={v:spec[v]['weights'] for v in ('tav','tv')}
        def infer(path,v):
            net=mask_net(run.O2('m3ed_is10' if ds=='f1' else 'm3ed'),v)
            net.load_state_dict(load(path))
            return torch.cat(list(run.cache([net.cpu()],rows,'cpu').values()),1)[0]
        tv=[]
        for i,s in enumerate((0,1,42)):
            path=base/'O2_M3ED_Audio_20261214'/f'TV{ds[-1]}_{s}/best.pt'
            assert digest(path)==hashes['tv'][i]
            tv.append(infer(path,'tv'))
        tv=torch.stack(tv).mean(0)
    else:
        src=base/'O2_KDHigh_20261213'/ds
        sys.path[:0]=[str(src/'code'),str(src)]
        import kd
        os.chdir(src)
        cfg=kd.setup(ds,42)
        os.chdir(root)
        meta=read(src/'T1_A1'/f'{ds}.json')
        assert digest(src/'T1_A1'/f'{ds}.pt')==meta['cache']
        bank=load(src/'T1_A1'/f'{ds}.pt')
        keys=list(bank)
        assert keys==cfg['train_dialogue_ids']
        labels=[v[1] for v in bank.values()]
        tav=torch.cat([v[0] for v in bank.values()])
        css=base/'O2_CSSViews_20261215'
        other=load(css/f'{ds}_tv.pt')
        assert list(other)==keys and all(torch.equal(other[k][1],bank[k][1]) for k in keys)
        tv=torch.cat([v[0] for v in other.values()])
        spec=read(css/f'{ds}_mix'/f'{ds}.json')
        hashes=dict(tav=list(meta['teachers'].values()),tv=list(spec['extra_teachers'].values()))
        def infer(path,v):
            net=mask_net(kd.reload_model(cfg,path),v)
            return torch.cat([net(b)['logits'][b['umask']].softmax(-1) for b in kd.loader(cfg,'train')])
    y=torch.cat(labels)
    lengths=list(map(len,labels))
    preds=[tav,tv]
    for v in ('ta','av'):
        parts=[]
        hashes[v]=[]
        for s in (0,1):
            d=root/f'{ds}_{v}_ce{s}'
            info=read(d/'meta.json')
            assert (d/'verified').exists() and digest(d/'prob.pt')==info['cache']
            b=load(d/'prob.pt')
            assert list(b)==keys and all(torch.equal(b[k][1],label) for k,label in zip(keys,labels))
            parts.append(torch.cat([t[0] for t in b.values()]))
            hashes[v].append(info['checkpoint'])
        d=archive/f'{ds}_{v}_teacher'
        path=d/('best.pt' if m3 else 'fit/best_test.pt')
        assert digest(path)==read(d/'teachers.json')['teachers'][2]
        hashes[v].append(digest(path))
        parts.append(infer(path,v))
        preds.append(torch.stack(parts).mean(0))
    assert len(set(sum(hashes.values(),[])))==12
    x=torch.stack(preds).double()
    assert x.min()>=0 and torch.allclose(x.sum(2),torch.ones_like(x[:,:,0]))
    idx=torch.arange(len(y)),y
    rival=x[0].clone()
    rival[idx]=0
    assert rival.sum(1).min()>0
    rival/=rival.sum(1,keepdim=True)
    for name in (['meldA','meldB'] if ds=='meld' else [ds]):
        w=torch.tensor(read(root/'weights.json')[name],dtype=torch.double)
        assert w.min()>=0 and abs(w.sum()-1)<1e-8
        full=(x*w[:,None,None]).sum(0).float()
        mass=(rival*(1-full[idx].double())[:,None]).float()
        mass[idx]=full[idx]
        assert torch.equal(full[idx],mass[idx])
        for mode,q in [('full',full),('mass',mass)]:
            assert q.min()>=0 and q.isfinite().all()
            torch.testing.assert_close(q.sum(1),torch.ones(len(q)))
            target=dict(zip(keys,zip(q.split(lengths),labels)))
            dest=root/f'{name}_{mode}.pt'
            torch.save(target,dest)
            meta=dict(cache=digest(dest),teachers=hashes,weights=w.tolist(),method=mode,alpha=1.,temperature=1.,n=len(y))
            dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))
            print(name,mode,len(y),q[idx].mean().item(),flush=True)

if sys.argv[1]=='weights':
    calibration()
else:
    prepare(sys.argv[1])
