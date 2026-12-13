"""Only aggregated validation statistics leave the training server."""
from pathlib import Path
import csv,json,pickle,hashlib
import numpy as np
from sklearn.metrics import f1_score

def read(p):
    return json.loads(p.read_text())

def group_stats():
    base=Path('../MM_Mixer_O2General_20261212/runs')
    cfg=read((base/'baseline-Ses01-iemocap_O2_seed0/config.json'))
    raw=Path(cfg['training']['pickle']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==cfg['pickle_sha256']
    labels=pickle.loads(raw,encoding='latin1')[2]
    for fold in range(1,5):
        for seed in [0,1,42]:
            tag=f'Ses0{fold}-iemocap_O2_seed{seed}'
            ref=base/('baseline-'+tag)
            ids=read(ref/'config.json')['dev_dialogue_ids']
            y=np.concatenate([labels[d] for d in ids])
            pos=np.concatenate([np.arange(len(labels[d])) for d in ids])
            masks=dict(first=pos==0,shift=(pos!=0)&(y!=np.roll(y,1)),same=(pos!=0)&(y==np.roll(y,1)))
            assert np.all(sum(masks.values())==1)
            for point in ('best_dev','fixed'):
                preds={}
                for mode in (['baseline','context','contrast','inter'] if point=='best_dev' else ['context','contrast','inter']):
                    p=ref if mode=='baseline' else Path('runs')/(mode+'-'+tag)
                    if mode in ('contrast','context'):
                        p=Path('../MM_Mixer_O2Contrast_20261213')/p
                    assert read(p/'config.json')['dev_dialogue_ids']==ids
                    r=read(p/(point+'_predictions.json'))
                    assert np.array_equal(y,r['labels'])
                    pred=preds[mode]=np.asarray(r['predictions'])
                    check=read(p/'history.json')[19] if point=='fixed' else read(p/'best_dev_metrics.json')
                    assert abs(f1_score(y,pred,average='weighted')-check['weighted_f1'])<1e-10
                for first,second in [('context','inter'),('contrast','inter')]+([('baseline','inter')] if point=='best_dev' else []):
                    a,b=preds[first]!=y,preds[second]!=y
                    for name,mask in masks.items():
                        yield dict(fold=fold,seed=seed,point=point,ref=first,mode=second,group=name,
                                   n=mask.sum(),orig=(mask&a).sum(),errors=(mask&b).sum(),
                                   fixed=(mask&a&~b).sum(),broken=(mask&~a&b).sum())
rows=list(group_stats())
with open('groups.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
