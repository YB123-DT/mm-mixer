from report import *
dest=root/'confirm'
results=[]
for s in seeds:
    base=root.parent/'dialogue_css_block_order_20261211/runs'/f'iemocap_O2_seed{s}'
    ref=read(base/'config.json')
    for m in ['baseline']+advance:
        p=base if m=='baseline' else dest/'runs'/f'{m}-Ses05-iemocap_O2_seed{s}'
        c=read(p/'config.json')
        h=read(p/'history.json')
        for k in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256','model'):
            assert c[k]==ref[k]
        assert [r['learning_rate'] for r in h[:20]]==[r['learning_rate'] for r in read(base/'history.json')[:20]]
        if m!='baseline':
            assert c['training']['selection']==c['selection']=='fixed20' and len(h)==20
            assert c['distillation']['mode']==m
            assert all('weighted_f1' not in r for r in h[:-1])
            assert read(p/'verify.json')['reloaded'] and read(p/'status.json')['epoch']==20
        results.append(dict(seed=s,mode=m,epoch=20,**{k:100*h[19][k] for k in ('weighted_f1','accuracy','macro_f1')}))
save('confirm/scores.csv',results)
for m in ['baseline']+advance:
    x=[r['weighted_f1'] for r in results if r['mode']==m]
    print(m,x,mean(x))
