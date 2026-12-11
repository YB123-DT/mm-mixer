"""Verify CSV evidence, summarize seed stability and dialogue-cluster intervals."""
import csv,hashlib,json,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from analysis import COMBINATIONS,SINGLES,CATEGORIES,LABELS,categorize,summarize_samples
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]

def read_rows(path):
 rows=[]
 with path.open(newline='') as f:
  for flat in csv.DictReader(f):
   label=int(flat['label']);pred={k:int(flat['pred_'+k]) for k in COMBINATIONS};eligible={k:bool(int(flat['eligible_'+k])) for k in COMBINATIONS};r=categorize(pred,label,eligible)
   assert r['category']==flat['category'] and r['text_negative']==bool(int(flat['text_negative']))
   assert all(r['correct'][k]==bool(int(flat['correct_'+k])) for k in COMBINATIONS)
   rows.append(dict(dataset=flat['dataset'],seed=int(flat['seed']),dialogue_id=flat['dialogue_id'],utterance_index=int(flat['utterance_index']),dialogue_length=int(flat['dialogue_length']),label=label,label_name=flat['label_name'],adjacent_shift=int(flat['adjacent_shift']),physical={m:bool(int(flat['physical_'+m])) for m in SINGLES},predictions=pred,eligible=eligible,**r))
 return rows

def metrics_check(rows,record):
 for metric in record['metrics']:
  k=metric['inputs'];n=len(rows);c=len(record['classes']);cm=[[0]*c for _ in range(c)]
  for r in rows:cm[r['label']][r['predictions'][k]]+=1
  assert cm==metric['confusion_matrix'] and sum(r['eligible'][k] for r in rows)==metric['signal_available_n']
  support=[sum(v) for v in cm];f1=[2*cm[i][i]/max(1,support[i]+sum(v[i] for v in cm)) for i in range(c)]
  assert abs(sum(s*v for s,v in zip(support,f1))/n-metric['weighted_f1'])<1e-12
  assert abs(sum(cm[i][i] for i in range(c))/n-metric['accuracy'])<1e-12
  assert all(abs(a-b)<1e-12 for a,b in zip(f1,metric['class_f1']))

def main():
 p=json.loads((HERE/'plan.json').read_text());dest=REPO/'results/dialogue_synib_phase1_20261211';dest.mkdir(parents=True,exist_ok=True)
 subprocess.run(['scp','-q','biggpu:'+p['root']+'/state.json',str(dest/'final_state.json')],check=True)
 state=json.loads((dest/'final_state.json').read_text());assert state['state']=='completed' and len(state['jobs'])==6
 subprocess.run(['scp','-q','-r','biggpu:'+p['root']+'/runs',str(dest)],check=True)
 summaries=[];data={};proofs=[]
 for j in p['jobs']:
  folder=dest/'runs'/j['id'];result=json.loads((folder/'result.json').read_text());assert result['state']=='verified' and result['checkpoint_sha256']==j['checkpoint_sha256'] and result['analysis_source_commit']==p['analysis_source_commit']
  assert result['original_tav_predictions_exact'] and result['original_tav_metrics_exact'] and result['parameters_unchanged'] and result['repeat_tav_logits_exact']
  assert hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()==result['sample_csv_sha256']
  rows=read_rows(folder/'samples.csv');recomputed=summarize_samples(rows,result['classes']);assert recomputed==result['summary'] and len(rows)==j['test_utterances'];metrics_check(rows,result)
  for key in ['weighted_f1','accuracy','macro_f1']:assert abs(result['metrics'][0][key]-j['baseline_metrics'][key])<1e-12
  summaries.append(dict(id=j['id'],dataset=j['dataset'],seed=j['seed'],summary=recomputed,metrics=result['metrics']));data[(j['dataset'],j['seed'])]=rows
  proofs.append(dict(id=j['id'],state='verified',n=len(rows),csv_sha256=result['sample_csv_sha256'],baseline_tav_exact=True,category_partition_and_metrics_recomputed=True))
 stable={};consensus=[]
 for ds in ['iemocap','meld']:
  indexed={seed:{(r['dialogue_id'],r['utterance_index']):r for r in data[(ds,seed)]} for seed in [0,1,42]};keys=set(indexed[0]);assert keys==set(indexed[1])==set(indexed[42])
  result=dict(n=len(keys),category_any={k:0 for k in CATEGORIES},category_2of3={k:0 for k in CATEGORIES},category_3of3={k:0 for k in CATEGORIES},joint_any=0,joint_2of3=0,joint_3of3=0,text_negative_any=0,text_negative_2of3=0,text_negative_3of3=0)
  for key in sorted(keys):
   rows=[indexed[seed][key] for seed in [0,1,42]];assert len({r['label'] for r in rows})==1 and all(r['physical']==rows[0]['physical'] for r in rows)
   cats=[r['category'] for r in rows];counts=Counter(cats);joint=sum(k in ['bimodal_candidate','strict_trimodal_candidate'] for k in cats);negative=sum(r['text_negative'] for r in rows)
   for name in CATEGORIES:
    result['category_any'][name]+=counts[name]>=1;result['category_2of3'][name]+=counts[name]>=2;result['category_3of3'][name]+=counts[name]==3
   for label,n in [('joint',joint),('text_negative',negative)]:
    for suffix,threshold in [('any',1),('2of3',2),('3of3',3)]:result[label+'_'+suffix]+=n>=threshold
   consensus.append(dict(dataset=ds,dialogue_id=key[0],utterance_index=key[1],label=rows[0]['label'],category_seed0=cats[0],category_seed1=cats[1],category_seed42=cats[2],joint_votes=joint,text_negative_votes=negative))
  stable[ds]=result
 rng=np.random.default_rng(p['bootstrap']['seed']);bootstrap={};draws={};observed={};names=[*CATEGORIES,'text_negative','joint_candidates','joint_among_tav_correct']
 for ds in ['iemocap','meld']:
  seeds=[next(r['summary'] for r in summaries if r['dataset']==ds and r['seed']==seed) for seed in [0,1,42]];dialogs=sorted(seeds[0]['by_dialogue']);vectors=[]
  for dialog in dialogs:
   g=[s['by_dialogue'][dialog] for s in seeds];assert len({v['n'] for v in g})==1
   vectors.append([g[0]['n'],np.mean([v['tav_correct'] for v in g]),*[np.mean([v['categories'][k] for v in g]) for k in CATEGORIES],np.mean([v['text_negative'] for v in g]),np.mean([v['joint_candidates'] for v in g])])
  matrix=np.array(vectors,dtype=float);total=matrix.sum(0);idx=rng.integers(0,len(dialogs),size=(p['bootstrap']['repetitions'],len(dialogs)));boot=matrix[idx].sum(1)
  vals=np.concatenate((boot[:,2:]/boot[:,:1],boot[:,-1:]/boot[:,1:2]),axis=1)*100;point=np.concatenate((total[2:]/total[0],[total[-1]/total[1]]))*100
  assert vals.shape[1]==len(names)
  draws[ds]=vals;observed[ds]=point
  bootstrap[ds]={name:dict(estimate_pp=float(point[i]),lower95_pp=float(np.quantile(vals[:,i],.025)),upper95_pp=float(np.quantile(vals[:,i],.975))) for i,name in enumerate(names)}
 delta=draws['iemocap']-draws['meld'];point=observed['iemocap']-observed['meld'];bootstrap['iemocap_minus_meld']={name:dict(difference_pp=float(point[i]),lower95_pp=float(np.quantile(delta[:,i],.025)),upper95_pp=float(np.quantile(delta[:,i],.975))) for i,name in enumerate(names)}
 summary=dict(state='verified',training_runs=0,checkpoints=6,combinations=7,runs=summaries,seed_stability=stable,dialogue_cluster_bootstrap=bootstrap,bootstrap_protocol=p['bootstrap'],scope=p['intervention_scope'],category_definitions=LABELS)
 (dest/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n');(dest/'audit.json').write_text(json.dumps(dict(state='verified',runs=proofs,mutually_exclusive_exhaustive_categories=True,no_training=True),indent=2)+'\n')
 with (dest/'seed_consensus.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(consensus[0]));w.writeheader();w.writerows(consensus)
 lines=['# Selective Dialogue SynIB：Phase 1输入干预诊断','','6个现有因果M4 checkpoint×7种全对话输入组合，零训练。TAV精确复现原保存预测与全部指标；参数不变、mask正确。指标包含全部Test话语；协同分类的正确性排除目标位置保留输入全部缺失时的bias猜对。','', '类别规则见实验README；六类互斥穷尽，其中A/V单模态充分是为防止高估协同而补列。这里是固定模型输入干预候选，不是信息论协同的测量，也不是分别训练的单模态表现。','','| 数据集 | Seed | N | 文本充分 | A/V单模态充分 | 双模态候选 | 严格三模态候选 | 广义负迁移 | 未解决 | 其中：文本负迁移 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 fmt=lambda count,n:f'{count} ({100*count/n:.2f}%)'
 for r in summaries:
  g=r['summary'];lines.append('| '+' | '.join([r['dataset'],str(r['seed']),str(g['n']),*[fmt(g['categories'][k],g['n']) for k in CATEGORIES],fmt(g['text_negative'],g['n'])])+' |')
 lines+=['','## 三种子候选稳定性','','| 数据集 | N | 协同候选任一seed | ≥2/3 seed | 3/3 seed | 文本负迁移≥2/3 | 文本负迁移3/3 |','|---|---:|---:|---:|---:|---:|---:|']
 for ds,g in stable.items():lines.append('| '+' | '.join([ds,str(g['n']),*[fmt(g[k],g['n']) for k in ['joint_any','joint_2of3','joint_3of3','text_negative_2of3','text_negative_3of3']]])+' |')
 lines+=['','## 七种组合的指标','','以下是同一固定模型推理删除输入，未分别训练。无保留输入的目标位置仍进入WF1/ACC分母，其数量单列。','','| 数据集 | Seed | 输入 | WF1 | ACC | 有输入样本数 | 无输入样本数 | 有输入样本ACC |','|---|---:|---|---:|---:|---:|---:|---:|']
 for r in summaries:
  for m in r['metrics']:lines.append('| '+' | '.join([r['dataset'],str(r['seed']),m['inputs'],f"{100*m['weighted_f1']:.4f}",f"{100*m['accuracy']:.4f}",str(m['signal_available_n']),str(m['no_signal_n']),f"{100*m['eligible_accuracy']:.4f}" if m['eligible_accuracy'] is not None else '—'])+' |')
 lines+=['','## 对话聚类bootstrap描述性区间','','每次以对话为单位重采样，同一话语的三个种子一起保留；百分比按话语加权。区间只描述当前Test对话的重采样波动，不建立跨数据集的因果解释。','','| 项目 | IEMOCAP估计% | MELD估计% | IEM−MELD pp [95%区间] |','|---|---:|---:|---:|']
 for name in names:
  a=bootstrap['iemocap'][name];b=bootstrap['meld'][name];v=bootstrap['iemocap_minus_meld'][name];lines.append('| '+' | '.join([name,f"{a['estimate_pp']:.3f}",f"{b['estimate_pp']:.3f}",f"{v['difference_pp']:+.3f} [{v['lower95_pp']:+.3f}, {v['upper95_pp']:+.3f}]"])+' |')
 lines+=['','## 三模态在目标位置都存在的子集','','干预仍覆盖整段历史；这个分层只控制目标位置的物理缺失，不把历史路径效应误称为目标句本身三模态必需。','','| 数据集 | Seed | 当前TAV均存在N | 双模态候选 | 严格三模态候选 |','|---|---:|---:|---:|---:|']
 for r in summaries:
  g=r['summary']['by_physical'].get('TAV')
  if g:lines.append('| '+' | '.join([r['dataset'],str(r['seed']),str(g['n']),fmt(g['categories']['bimodal_candidate'],g['n']),fmt(g['categories']['strict_trimodal_candidate'],g['n'])])+' |')
 lines+=['','逐样本预测与类别见runs/*/samples.csv；逐类别/物理可用性/对话统计、组合混淆矩阵见runs/*/result.json；跨种子标签见seed_consensus.csv。所有模式及负结果保留。']
 text='\n'.join(lines)+'\n';(dest/'README.md').write_text(text);print('\n'.join(lines[:18]))
if __name__=='__main__':main()
