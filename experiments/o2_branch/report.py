"""Verify and summarize all paired IEMOCAP runs, from repository root."""
import csv,json
from pathlib import Path
import numpy as np

out=Path('results/o2_branch')
def read(p):
    return json.loads(p.read_text())

scores=[]
stats=[]
for seed in [0,1,42]:
    key='iemocap_O2_seed'+str(seed)
    paths={'O2':out.parent/'dialogue_css_block_order_20261211/runs'/key,
           'graph':out.parent/'o2_residual_graph/runs'/('graph-'+key)}
    paths.update({m:out/'runs'/(m+'-'+key) for m in ('linear','shrink','project')})
    base=read(paths['O2']/'config.json')
    peaks={}
    for mode,p in paths.items():
        cfg=read(p/'config.json')
        for k in ('model','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert base[k]==cfg[k],k
        for k,v in base['training'].items():
            if k!='output':
                assert v==cfg['training'][k],k
        h=read(p/'history.json')
        assert len(h)==100 and np.isfinite([r['train_loss'] for r in h]).all()
        x=np.array([r['weighted_f1']*100 for r in h])
        peak=read(p/'best_test_metrics.json')
        assert peak['epoch']==x.argmax()+1
        peaks[mode]=x.argmax()
        pr=read(out/'probe'/(mode+'-'+key+'.json'))
        assert not pr['reloaded_flips'] and pr['counts'][0]==5810
        scores.append(dict(mode=mode,seed=seed,epoch=peak['epoch'],peak=x.max(),macro=100*peak['macro_f1'],
            acc=100*peak['accuracy'],at_o2=x[peaks['O2']],last10=x[-10:].mean(),final=x[-1],
            tied_delta=pr['tied_delta'],tied_flips=pr['tied_flips'],gap1=pr['relative_gap'][0],gap2=pr['relative_gap'][1],
            **dict(zip(('mean1','diff1','mean2','diff2'),pr['cos']))))
        if mode in ('O2','graph'):
            continue
        verify=read(p/'verify.json')
        assert verify['reloaded'] and verify['parameters']==base['parameter_count']+12
        assert verify['mode']==mode and read(p/'status.json')['state']=='complete'
        rows=[json.loads(line) for line in (p/'diagnostics.jsonl').read_text().splitlines()]
        assert [r['epoch'] for r in rows]==list(range(1,101))
        data=np.array([r['batches'] for r in rows])
        assert data.shape==(100,4,36) and np.isfinite(data).all()
        assert np.all(data[:,:,0].sum(1)==5810)
        for phase,z in [('all',data),('first10',data[:10]),('last10',data[-10:])]:
            a=z.reshape(-1,36)
            for j,branch in enumerate(['mean1','diff1','mean2','diff2']):
                cos,rg,hg,rp,hp,change,ra,ha=a[:,4+8*j:12+8*j].T
                assert not change[cos>=0].any()
                stats.append(dict(mode=mode,seed=seed,phase=phase,branch=branch,batches=len(a),
                    paired=int(((a[:,2]>0)&(a[:,3]>0)).sum()),cos=cos.mean(),conflict=100*(cos<0).mean(),
                    raw_adverse=100*(np.minimum(rg,hg)<-1e-4).mean(),
                    candidate_adverse=100*(np.minimum(rp,hp)<-1e-4).mean(),
                    adam_adverse=100*(np.minimum(ra,ha)<-1e-4).mean(),
                    candidate_change=100*change.mean()))
for file,rows in [('scores',scores),('gradients',stats)]:
    with (out/(file+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
for m in paths:
    g=[r for r in scores if r['mode']==m]
    print(m, [(r['epoch'],round(float(r['peak']),3),r['tied_flips']) for r in g])
    print({k:round(float(np.mean([r[k] for r in g])),4) for k in list(g[0])[3:]})
    for b in ('mean1','diff1','mean2','diff2'):
        v=[r for r in stats if (r['mode'],r['phase'],r['branch'])==(m,'all',b)]
        if v:
            print(b,*(round(float(np.mean([r[k] for r in v])),2) for k in ('cos','conflict','raw_adverse','candidate_adverse','adam_adverse','candidate_change')))

with (out/'README.md').open('w') as f:
    print("""# IEMOCAP 两层 M 轴分支实验

复用 O2 和 Graph 三种子，新增三种设定各 3 次训练，每次 100 轮，每轮 4 次更新。全部沿用 CSS、相同输入划分与因果顺序，标准 CE。新增模型均为 2,608,270 个参数。对照按历史 Test 峰值列出，存在选轮偏差。固定末十轮也来自测试集。未运行 MELD。

|方案|种子 0 / 1 / 42 峰值 WF1|均值 ± 样本标准差|按 O2 峰值轮|末十轮|重绑改判数 0 / 1 / 42|重绑后平均 Δ|
|---|---|---:|---:|---:|---|---:|""",file=f)
    for m in paths:
        g=[r for r in scores if r['mode']==m]
        def avg(k):
            return np.mean([r[k] for r in g])
        x=[r['peak'] for r in g]
        print(f"|{m}|"+' / '.join(f'{u:.3f}' for u in x)+
              f"|{avg('peak'):.3f} ± {np.std(x,ddof=1):.3f}|{avg('at_o2'):.3f}|{avg('last10'):.3f}|"+
              ' / '.join(str(r['tied_flips']) for r in g)+f"|{avg('tied_delta'):+.3f}|",file=f)
    print("""
重绑将差异分支的六条边恢复成均值分支的权重，保留其他训练参数。O2 和 Graph 本就共享权重。linear 仅拆权重，shrink 再加软阈值，project 进一步分支投影。

## 训练批次诊断

|方案|分支|平均余弦|组间反向 %|实际更新与任一组反向 %|
|---|---|---:|---:|---:|""",file=f)
    for m in ('linear','shrink','project'):
        for b in ('mean1','diff1','mean2','diff2'):
            g=[r for r in stats if r['phase']=='all' and r['mode']==m and r['branch']==b]
            print(f'|{m}|{b}|'+''.join(f'{avg(k):.3f}|' for k in ('cos','conflict','adam_adverse')),file=f)
    print("""
mean 和 diff 分别为均值与差异分支，数字表示层号。纠正和改错按同模型整段遮挡音视频前后的正误分组。组间反向只说明两个局部目标方向不同，不能说明干预有益。分支投影只处理两组的梯度，其他样本和优化器动量仍会影响总更新。

[实现与统计定义](../../experiments/o2_branch/README.md) · [分种子与冻结探针](scores.csv) · [分阶段梯度统计](gradients.csv) · [设备及退出记录](jobs.txt)""",file=f)
