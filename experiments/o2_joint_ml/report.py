from pathlib import Path
import csv
import json
import statistics as st

root=Path('results/o2_joint_ml')
old=root.parent/'dialogue_css_block_order_20261211/runs'
rows=[]
ablations=[]


def read(p):
    return json.loads(p.read_text())


def save(name,data):
    with (root/name).open('w') as f:
        out=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        out.writeheader()
        out.writerows(data)


for ds,n in [('iemocap',1623),('meld',2610)]:
    for seed in (0,1,42):
        ref=old/f'{ds}_O2_seed{seed}'
        c=read(ref/'config.json')
        for mode in ('J0','J1','J2'):
            p=ref if mode=='J0' else root/'runs'/f'{ds}-{seed}-{mode}'
            a=read(p/'config.json')
            h=read(p/'history.json')
            b=read(p/'best_test_metrics.json')
            peak=max(h,key=lambda r:r['weighted_f1'])
            assert len(h)==c['training']['epochs']
            assert all(b[k]==peak[k] for k in ('epoch','weighted_f1','accuracy','class_f1'))
            if mode=='J0':
                v=read(p/'verification.json')
                assert v['fresh_prediction_replay_exact'] and v['test_samples']==n
                rates=[r['learning_rate'] for r in h]
            else:
                for k in ('train_dialogue_ids','test_dialogue_ids','model','pickle_sha256'):
                    assert a[k]==c[k]
                assert a['training']==dict(c['training'],joint=mode,output=a['training']['output'])
                assert a['parameter_count']==c['parameter_count']-132114
                assert [r['learning_rate'] for r in h]==rates
                v=read(p/'verify.json')
                assert v['reloaded'] and v['n']==n and read(p/'status.json')['state']=='complete'
                if mode=='J1':
                    trace=[r['order_hash'] for r in h]
                    z=read(p/'intervention.json')
                    assert z['none']['wf1']==b['weighted_f1']
                    ablations.append(dict(dataset=ds,seed=seed,**{k:100*(z[k]['wf1']-b['weighted_f1']) for k in ('first','second','both')}))
                else:
                    assert trace==[r['order_hash'] for r in h]
            rows.append(dict(dataset=ds,seed=seed,mode=mode,epoch=b['epoch'],wf1=b['weighted_f1']*100,
                             acc=b['accuracy']*100,macro=b['macro_f1']*100,
                             last10=100*st.mean(r['weighted_f1'] for r in h[-10:]),
                             **dict(zip(c['classes'],[100*x for x in b['class_f1']]))))
    group=[r for r in rows if r['dataset']==ds]
    save(ds+'.csv',group)
    for mode in ('J0','J1','J2'):
        g=[r for r in group if r['mode']==mode]
        print(ds,mode,[round(r['wf1'],4) for r in g],*(round(st.mean(r[k] for r in g),4) for k in ('wf1','acc','macro','last10')),round(st.stdev(r['wf1'] for r in g),4))
    print('disable',*[round(st.mean(r[k] for r in ablations[-3:]),4) for k in ('first','second','both')])
save('interventions.csv',ablations)
