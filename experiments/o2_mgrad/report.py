import json,csv
from pathlib import Path
import numpy as np

root=Path('results/o2_mgrad')
def read(p):
    return json.loads(p.read_text())

def write(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

scores=[]
phases=[]
for ds in ['iemocap','meld']:
    for mode in ['audit','project','step']:
        for seed in (0,1,42):
            key=f'{ds}_O2_seed{seed}'
            p=root/'runs'/(mode+'-'+key)
            ref=root.parent/'dialogue_css_block_order_20261211/runs'/key
            c=read(p/'config.json')
            b=read(ref/'config.json')
            for k in ('model','train_dialogue_ids','test_dialogue_ids','parameter_count','pickle_sha256'):
                assert b[k]==c[k]
            for k,v in b['training'].items():
                if k!='output':
                    assert c['training'][k]==v
            assert read(p/'status.json')['state']=='complete'
            verify=read(p/'verify.json')
            assert verify['reloaded'] and verify['mode']==mode and verify['parameters']==c['parameter_count']
            h=read(p/'history.json')
            old=read(ref/'history.json')
            if mode=='audit':
                assert all(r['weighted_f1']==s['weighted_f1'] and r['train_loss']==s['train_loss'] for r,s in zip(h,old))
            x=np.array([r['weighted_f1'] for r in h])*100
            y=np.array([r['weighted_f1'] for r in old])*100
            assert len(h)==len(old)==c['training']['epochs']
            peak=read(p/'best_test_metrics.json')
            assert peak['epoch']==x.argmax()+1
            logs=[json.loads(l) for l in (p/'diagnostics.jsonl').read_text().splitlines()]
            assert [r['epoch'] for r in logs]==list(range(1,len(h)+1))
            a=np.array([r['batches'] for r in logs])
            assert a.shape==(len(h),4 if ds=='iemocap' else 36,30 if mode=='step' else 20)
            assert np.isfinite(a).all() and np.all(a[:,:,0].sum(1)==(5810 if ds=='iemocap' else 11098))
            scores.append(dict(ds=ds,mode=mode,seed=seed,epoch=peak['epoch'],peak=x.max(),
                delta_peak=x.max()-y.max(),at_base_epoch=x[y.argmax()]-y.max(),acc=peak['accuracy']*100,
                macro=peak['macro_f1']*100,last=x[-1],tail=x[-10:].mean(),delta_tail=(x-y)[-10:].mean(),
                early=x[:10].mean(),mean_diff=(x-y).mean()))
            for phase,v in [('all',a),('through_base_peak',a[:y.argmax()+1]),('after_base_peak',a[y.argmax()+1:]),('first10',a[:10]),('middle',a[10:-10]),('last10',a[-10:])]:
                v=v.reshape(-1,v.shape[-1])
                valid=(v[:,2]>0)&(v[:,3]>0)
                for layer,offset in [(1,4),(2,12)]:
                    cols=v[valid,offset:offset+8]
                    cos,rg,hg,rp,hp,change,ra,ha=cols.T
                    conflict=cos<0
                    assert np.all(change[~conflict]==0)
                    post=v[:,offset+6:offset+8]
                    if mode=='step':
                        start=20+5*(layer-1)
                        pre=v[:,start:start+2]
                        assert np.array_equal(post,v[:,start+2:start+4])
                        delta=v[:,start+4]
                        assert np.all(delta[(pre>=0).all(1)]==0)
                    else:
                        pre=post
                        delta=np.zeros(len(v))
                    phases.append(dict(ds=ds,mode=mode,seed=seed,phase=phase,layer=layer,batches=len(v),paired=len(cols),
                        rescued_pct=100*v[:,2].sum()/v[:,1].sum(),hurt_pct=100*v[:,3].sum()/v[:,1].sum(),
                        pair_cos=cos.mean(),conflict_pct=100*conflict.mean(),pcgrad_change_pct=100*change.mean(),
                        rescue_raw_negative=100*(rg<0).mean(),hurt_raw_negative=100*(hg<0).mean(),
                        pcgrad_rescue_negative=100*(rp<0).mean(),pcgrad_hurt_negative=100*(hp<0).mean(),
                        rescue_adam_negative=100*(ra<0).mean(),hurt_adam_negative=100*(ha<0).mean(),
                        rescue_adam_cos=ra.mean(),hurt_adam_cos=ha.mean(),
                        pre_either_pct=100*(pre.min(1)<-1e-4).mean(),
                        post_either_pct=100*(post.min(1)<-1e-4).mean(),
                        pre_either_strict_pct=100*(pre.min(1)<0).mean(),
                        post_either_strict_pct=100*(post.min(1)<0).mean(),
                        step_change_pct=100*delta.mean(),
                        step_change_p95_pct=100*np.percentile(delta,95),
                        pre_severe_pct=100*(pre.min(1)<-0.01).mean(),
                        pre_adverse_cos=100*(-pre.min(1)).clip(min=0).mean(),
                        post_adverse_cos=100*(-post.min(1)).clip(min=0).mean(),post_min=post.min(),
                        post_severe_pct=100*(post.min(1)<-0.01).mean()))
write('scores.csv',scores)
write('phases.csv',phases)
for ds in ['iemocap','meld']:
    for mode in ['audit','project','step']:
        group=[r for r in scores if r['ds']==ds and r['mode']==mode]
        print(ds,mode,[round(x['peak'],3) for x in group],round(np.std([x['peak'] for x in group],ddof=1),3))
        print({k:round(np.mean([x[k] for x in group]).item(),3) for k in list(group[0])[4:]})
        for layer in [1,2]:
            for phase in ['all','through_base_peak','after_base_peak']:
                g=[r for r in phases if (r['ds'],r['mode'],r['layer'],r['phase'])==(ds,mode,layer,phase)]
                print(layer,phase,*(round(np.mean([x[k] for x in g]),3) for k in ('paired','pair_cos','conflict_pct','pcgrad_change_pct','pre_either_pct','post_either_pct','step_change_pct','post_severe_pct')))
