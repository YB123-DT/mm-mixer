from analyze import *
out=[]
for f,s in itertools.product(folds,seeds):
    key=f'Ses0{f}-iemocap_O2_seed{s}'
    orig=root.parent/'o2_general/runs'/('baseline-'+key)
    ref=read(orig/'config.json')
    for mode,p in [('baseline',orig),('agree',root/'runs'/('agree-'+key)),('audio1',root/'audio/runs'/('audio1-'+key))]:
        c=read(p/'config.json')
        for k in ('model','train_dialogue_ids','dev_dialogue_ids','pickle_sha256','parameter_count'):
            assert c[k]==ref[k]
        for k,v in ref['training'].items():
            if k not in ('output','axis_mode'):
                assert c['training'][k]==v,k
        assert c['training']['axis_mode']==mode
        assert not set(c['train_dialogue_ids'])&set(c['dev_dialogue_ids'])
        assert all(i[:5]==key[:5] for i in c['dev_dialogue_ids'])
        assert all(i[:5]!=key[:5] and not i.startswith('Ses05') for i in c['train_dialogue_ids'])
        assert read(p/'status.json')['state']=='complete' and read(p/'verify.json')['reloaded']
        h=read(p/'history.json')
        assert len(h)==100 and np.isfinite([r['train_loss'] for r in h]).all()
        a=np.array([r['weighted_f1']*100 for r in h])
        b=read(p/'best_dev_metrics.json')
        assert b['epoch']==a.argmax()+1 and b['selection']=='strict_peak_dev_wf1'
        if mode=='baseline':
            idx=a.argmax()
        rec=dict(fold=f,seed=s,mode=mode,epoch=b['epoch'],peak=a.max(),fixed=a[19],at_base=a[idx],near=a[14:25].mean(),tail=a[-10:].mean(),macro20=100*h[19]['macro_f1'],acc20=100*h[19]['accuracy'])
        if mode=='agree':
            arr=np.array([r['edge_mask'] for r in h])
            assert arr.shape==(100,3,13)
            assert not arr[arr[:,:,0]<3,1:].any()
            rec.update(active_pct=100*(arr[:,:,0]==3).mean(),masked_pct=arr[:,:,1:].mean()*100)
        out.append(rec)
write('scores.csv',out)
for m in ('baseline','agree','audio1'):
    get=lambda k,m:np.array([r[k] for r in out if r['mode']==m]).reshape(4,3)
    for k in ('fixed','peak','near','tail','macro20','acc20','at_base'):
        x=get(k,m)
        d=x-get(k,'baseline')
        print(m,k,round(x.mean(),4),round(d.mean(),4),d.mean(1).round(3),int((d>0).sum()))
    if m=='agree':
        print('mask',get('active_pct',m).mean(),get('masked_pct',m).mean())
