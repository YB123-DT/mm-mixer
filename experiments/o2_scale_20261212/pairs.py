"""Usage from repository root: python experiments/o2_scale_20261212/pairs.py CACHE"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path('results/o2_scale_20261212')
manifest = json.loads((root/'audit.json').read_text())['runs']
lines = ['# O2 出口槽位的有向类别对诊断','',
         '每格为三种子等权均值 / 中位数 [Q1, Q3]，分位数先分种子计算。正值支持箭头右侧类别，负值支持真实类别。方向为三种子各自均值符号，依次为 0、1、42。末列为至少两个槽位同向支持右侧的比例。','',
         '|数据集与方向|样本|匹配数 / 候选数，逐种子|T|A|V|偏置差|总间隔均值|方向 T A V|多槽支持右侧 % 逐种子|',
         '|---|---|---|---|---|---|---:|---:|---|---|']
details = []
for ds,pairs in [('meld',[(2,0),(3,0),(5,0)]),
                 ('iemocap',[(0,4),(4,0),(3,5),(5,3),(1,5),(5,1),(2,5),(5,2)])]:
    ref = json.loads(Path(f'results/dialogue_shortcut_probes_20261211/frozen/{ds}_T_test.json').read_text())['rows']
    ids = np.array([r['dialogue_id'] for r in ref])
    pos = np.array([r['utterance_index'] for r in ref])
    y = np.array([r['label'] for r in ref])
    sp = np.array([r['speaker_slot'] for r in ref])
    switch = np.where(pos==0,2,sp!=np.roll(sp,1))
    length = np.unique(ids,return_inverse=True,return_counts=True)
    rel = pos/np.maximum(1,length[2][length[1]]-1)
    prob = []
    for mod in 'TAV':
        rows = json.loads(Path(f'results/dialogue_synib_negative_followup_20261211/confidence/{ds}_{mod}_seed0.json').read_text())['rows']
        assert [(r['dialogue_id'],r['utterance_index'],r['label']) for r in rows]==list(zip(ids,pos,y))
        prob.append([r['probabilities'] for r in rows])
    runs = []
    for run in manifest:
        if run['dataset']!=ds:
            continue
        path = Path(sys.argv[1])/(Path(run['run']).name+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==run['export']
        x = dict(np.load(path))
        assert np.array_equal(ids,x['ids']) and np.array_equal(y,x['y'])
        runs.append(x)
    assert [r['seed'] for r in manifest if r['dataset']==ds]==[0,1,42]
    for c,k in pairs:
        name = ds+' '+runs[0]['classes'][c]+' → '+runs[0]['classes'][k]
        results = []
        for seed,x in zip((0,1,42),runs):
            a,z = x['a'],x['z']
            p,q = (-z).argsort(axis=1)[:,:2].T
            v = x['part'][:,k]-x['part'][:,c]
            gap = z[:,k]-z[:,c]
            bias = x['bias'][k]-x['bias'][c]
            assert abs(v.sum(1)+bias-gap).max()<1e-4
            err = np.where((y==c)&(p==k))[0]
            cor = np.where((y==c)&(p==c))[0]
            difficulty = np.average(np.array(prob).transpose(1,2,0)[np.arange(len(y)),y],axis=1,weights=a)
            def diff(u):
                return abs(u[err,None]-u[None,cor])
            same = ids[err,None]==ids[None,cor]
            eligible = (a[err,None]==a[None,cor]).all(-1)
            cost = (diff(difficulty)/.15 + diff(np.log1p(abs(gap))) +
                    (switch[err,None]!=switch[None,cor]) + diff(rel) + (~same) +
                    (same & (sp[err,None]!=sp[None,cor]))*.5 +
                    ((q[err,None]==c)!=(q[None,cor]==k)))
            ok = eligible & (diff(difficulty)<=.20)
            ii,jj = linear_sum_assignment(np.where(ok,cost,1e6))
            keep = ok[ii,jj]
            e,r = err[ii[keep]],cor[jj[keep]]
            assert len(e)>0 and len(set(r))==len(e) and (gap[e]>0).all() and (gap[r]<0).all()
            def multi(idx):
                return 100*((v[idx]>1e-9).sum(1)>=2).mean()
            details_count = dict(ds=ds,seed=seed,n=len(e),single=((v[e]>1e-9).sum(1)==1).sum(),zero=((v[e]>1e-9).sum(1)==0).sum(),
                ta=(v[e,:2]>1e-9).all(1).sum(),right_multi=((v[r]<-1e-9).sum(1)>=2).sum(),
                same_n=same[ii[keep],jj[keep]].sum(),same_multi=(((v[e]>1e-9).sum(1)>=2)& (ids[e]==ids[r])).sum())
            results.append(dict(**details_count,v=v,gap=gap,bias=bias,e=e,r=r,err=err,cor=cor,
                full=multi(err),matched=multi(e),same=(ids[e]==ids[r]).mean(),
                sw=(switch[e]==switch[r]).mean(),difficulty=abs(difficulty[e]-difficulty[r]).mean(),
                pair=((q[e]==c)&(q[r]==k)).sum(),strict=multi(e[(q[e]==c)&(q[r]==k)]) if ((q[e]==c)&(q[r]==k)).any() else None,
                strong=100*((v[e]>.1*gap[e,None]).sum(1)>=2).mean()))
        for key,pool,title in [('r','cor','正确'),('e','err','错误')]:
            stats = []
            for t in results:
                values=t['v'][t[key]]
                stats.append(np.vstack([values.mean(0),np.percentile(values,[50,25,75],axis=0)]))
            means=np.array(stats)[:,0]
            summary=np.mean(stats,0).T
            counts=' '.join(f"{len(t[key])}/{len(t[pool])}" for t in results)
            cells=[f'{m:+.2f} / {med:+.2f} [{l:+.2f}, {u:+.2f}]' for m,med,l,u in summary]
            signs=' '.join(''.join('+' if n>0 else '−' for n in col) for col in means.T)
            multi=' / '.join(f"{100*((t['v'][t[key]]>1e-9).sum(1)>=2).mean():.1f}" for t in results)
            bias=np.mean([t['bias'] for t in results])
            margin=np.mean([t['gap'][t[key]].mean() for t in results])
            lines.append('|'+ '|'.join([name,title,counts,*cells,f'{bias:+.3f}',f'{margin:+.2f}',signs,multi])+'|')
            print(name,title,counts,np.round(summary[:,0],2),round(bias,3),round(margin,2),signs,multi)
        details.extend(results)
        print('full strong strict',[[round(t[u],2) if t[u]!=None else None for u in ['full','strong','pair','strict']] for t in results])
for k in ('same','sw','difficulty','full','strong','matched'):
    print(k,np.average([t[k] for t in details],weights=[len(t['err' if k=='full' else 'e']) for t in details]))
print(sum(len(t['e']) for t in details),sum(len(t['err']) for t in details))
for ds in ('iemocap','meld'):
    a=[t for t in details if t['ds']==ds]
    print(ds,{k:sum(t[k] for t in a) for k in ('n','single','zero','ta','right_multi','same_n','same_multi')})
    print('strict',sum(t['pair'] for t in a),sum(round(t['pair']*t['strict']/100) for t in a if t['pair']))
lines += [
    '',
    '固定 O2 原始 Test 选轮，使用全部置信度。每个有向类别对比较同一真类中判对与判为指定对手的样本。每项是竞争类减真类的权重差与槽位的内积。偏置差对同一检查点和类别对固定。三槽加偏置还原总间隔，个别值因舍入显示为零。槽位已经混合，符号不代表原模态因果作用。',
    '',
    '每个种子、每个方向单独做最大覆盖的一对一最小代价匹配。硬约束为相同模态可用性、独立 T/A/V 模型可用分支对真类的平均概率差 ≤ 0.20。代价兼顾难度、对话 ID、轮次相对位置、换人状态、同对话内说话人、绝对间隔大小及对手是否同为第二名。难度为代理指标。允许跨对话配对和跨方向重复使用对照。Neutral 与 Frustration 按实际高频混淆纳入。',
    '',
    '全部 1286 条种子级错例中匹配 1163 条，难度平均绝对差 0.094，换人状态一致 89.2%。种子间重复话语不视为独立样本。以下合并计数按条数加权。',
    '',
    '至少两槽支持错误类别的比例为 IEMOCAP 813/932、MELD 212/231，单槽为 119/932、19/231。正确样本至少两槽支持真类为 820/932、205/231。将支持阈值提高到各自总正间隔的 10%，合计仍有 80.9% 的匹配错例获得多槽支持。',
    '',
    '仅看同对话配对分别为 402/472 和 34/37。仅看正误双方前两名恰为同一对类别的匹配子集分别为 591/704 和 89/102。MELD 后一子集仅含 5 条 Fear 和 0 条 Disgust，无法据此判断两类在严格条件下的稳定性。'
]
(root/'PAIRS.md').write_text('\n'.join(lines)+'\n')
