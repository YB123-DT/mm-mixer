import csv,json
from pathlib import Path
import numpy as np

root=Path('results/o2_value')
def read(p):
    return json.loads(p.read_text())

def write(name,items):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
        w.writeheader()
        w.writerows(items)

scores=[]
stats=[]
for seed in [0,1,42]:
    key='iemocap_O2_seed'+str(seed)
    base=root.parent/'dialogue_css_block_order_20261211/runs'/key
    ref=read(base/'config.json')
    modes={'graph':root.parent/'o2_residual_graph/runs'/('graph-'+key),
           'shrink':root.parent/'o2_branch/runs'/('shrink-'+key),
           **{m:root/'runs'/(m+'-'+key) for m in ('G1','G2')}}
    for mode,p in modes.items():
        c=read(p/'config.json')
        for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert c[k]==ref[k]
        for k,v in ref['training'].items():
            if k!='output':
                assert c['training'][k]==v
        h=read(p/'history.json')
        assert len(h)==100 and np.isfinite([r['train_loss'] for r in h]).all()
        x=np.array([r['weighted_f1']*100 for r in h])
        peak=read(p/'best_test_metrics.json')
        assert x.argmax()+1==peak['epoch']
        if mode=='graph':
            idx=x.argmax()
        rec=dict(mode=mode,seed=seed,parameters=c['parameter_count'],epoch=peak['epoch'],peak=x.max(),
                 acc=100*peak['accuracy'],macro=100*peak['macro_f1'],at_graph=x[idx],last10=x[-10:].mean(),final=x[-1])
        scores.append(rec)
        if mode=='shrink':
            continue
        pr=read(root/'probe'/(mode+'-'+key+'.json'))
        assert pr['counts'][0]==5810 and pr['reloaded_flips']==0
        rec.update({k:pr[k] for k in ('tied_delta','tied_flips','rescued','harmed')})
        rec.update(gap1=pr['relative_gap'][0],gap2=pr['relative_gap'][1])
        rec.update(zip(('main1','diff1','main2','diff2'),pr['cos']))
        rec.update(zip(('between1_R','between1_H','between2_R','between2_H'),pr['between']))
        if mode=='graph':
            assert pr['tied_flips']==0
            continue
        assert read(p/'status.json')['state']=='complete'
        v=read(p/'verify.json')
        assert v['reloaded'] and v['mode']==mode and v['parameters']==2739330+12*(mode=='G2')
        logs=[json.loads(l) for l in (p/'diagnostics.jsonl').read_text().splitlines()]
        assert [r['epoch'] for r in logs]==list(range(1,101))
        a=np.array([r['batches'] for r in logs])
        assert a.shape==(100,4,36) and np.isfinite(a).all() and (a[:,:,0].sum(1)==5810).all()
        for phase,z in [('all',a),('through_graph_peak',a[:idx+1]),('last10',a[-10:])]:
            flat=z.reshape(-1,36)
            for j,branch in enumerate(('main1','diff1','main2','diff2')):
                cos,rg,hg,_,_,_,ra,ha=flat[:,4+8*j:12+8*j].T
                stats.append(dict(mode=mode,seed=seed,phase=phase,branch=branch,batches=len(flat),
                    paired=int((flat[:,2:4]>0).all(1).sum()),cos=cos.mean(),conflict=100*(cos<0).mean(),
                    raw_adverse=100*(np.minimum(rg,hg)<-1e-4).mean(),
                    adam_adverse=100*(np.minimum(ra,ha)<-1e-4).mean()))
write('scores.csv',scores)
write('gradients.csv',stats)
for m in modes:
    g=[r for r in scores if r['mode']==m]
    print(m,[(r['epoch'],round(float(r['peak']),3),r.get('tied_flips')) for r in g])
    print({k:round(float(np.mean([r[k] for r in g])),4) for k in list(g[0])[4:]})
    for b in ('main1','diff1','main2','diff2'):
        v=[r for r in stats if (r['mode'],r['phase'],r['branch'])==(m,'all',b)]
        if v:
            print(b,*(round(float(np.mean([r[k] for r in v])),3) for k in ('cos','conflict','adam_adverse')))
