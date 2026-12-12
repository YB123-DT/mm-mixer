import csv,json
from pathlib import Path
import numpy as np

root=Path('results')
out=root/'o2_shortlist'
def read(p):
    return json.loads(p.read_text())
def scores(p,ref):
    c=read(p/'config.json')
    for k in ['pickle_sha256','train_dialogue_ids','test_dialogue_ids']:
        assert c[k]==ref[k]
    for k in ('lr','batch_size','epochs','seed','lr_scheduler','weight_decay'):
        assert c['training'][k]==ref['training'][k]
    for k in ('dropout','modality_dropout','dim','layers','block_order','causal'):
        assert c['model'][k]==ref['model'][k]
    x=np.array([v['weighted_f1'] for v in read(p/'history.json')])*100
    assert len(x)==ref['training']['epochs'] and np.isfinite(x).all()
    return x
rows=[]
for ds in ('iemocap','meld'):
    for folder,m in [('shortlist','k1'),('axes','joint'),('operators','kron'),('training','fast32'),('residual_graph','graph'),('branch','linear'),('source12',''),('lag36',''),('softlag','')]:
        for seed in (0,1,42):
            key=f'{ds}_O2_seed{seed}'
            p=root/('o2_'+folder)/'runs'/((m+'-' if m else '')+key)
            if not p.exists():
                assert ds=='meld' and m in ('k1','kron','fast32','graph','linear')
                continue
            base=root/'dialogue_css_block_order_20261211/runs'/key
            cfg=read(base/'config.json')
            a,b=scores(base,cfg),scores(p,cfg)
            d=b-a
            rows.append(dict(dataset=ds,model=m or folder,seed=seed,peak=b.max(),peak_delta=b.max()-a.max(),
                o2_epoch=a.argmax()+1,epoch=b.argmax()+1,at_o2=d[a.argmax()],tail_delta=d[-10:].mean(),
                average_delta=d.mean(),positive_epochs=int(sum(d>0)),flat_epochs=int(sum(d==0))))
with (out/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for mode,n in [('joint',48),('kron',12),('k1',12)]:
    data=list(csv.DictReader((out/(mode+'.csv')).open()))
    assert len(data)==n
    for ds,act in sorted(set((r['dataset'],r['action']) for r in data)):
        g=[r for r in data if (r['dataset'],r['action'])==(ds,act)]
        assert sorted(int(r['seed']) for r in g)==[0,1,42]
        print(mode,ds,act,round(float(np.mean([float(r['delta']) for r in g])),3),[round(float(r['delta']),3) for r in g],sum(int(r['flips']) for r in g),sum(int(r['vs_o2_flips']) for r in g))
with (out/'summary.md').open('w') as f:
    print("""# O2 结构回看

均为三种子 WF1。后四列与各自数据集同一种子 O2 相减再取均值。峰值由 Test 选轮，不能当作独立验证。末十轮、全程均值也使用同一测试集。

|数据集|模型|峰值 0 / 1 / 42|平均峰值|峰值差|O2 同轮差|末十轮差|全程差|
|---|---|---|---:|---:|---:|---:|---:|""",file=f)
    for ds,m in dict.fromkeys((r['dataset'],r['model']) for r in rows):
        group=[r for r in rows if (r['dataset'],r['model'])==(ds,m)]
        assert len(group)==3
        vals=' / '.join(f"{r['peak']:.3f}" for r in group)
        avg=lambda k:np.mean([r[k] for r in group])
        print(f"|{ds}|{m}|{vals}|{avg('peak'):.3f}|"+''.join(f"{avg(k):+.3f}|" for k in ('peak_delta','at_o2','tail_delta','average_delta')),file=f)
