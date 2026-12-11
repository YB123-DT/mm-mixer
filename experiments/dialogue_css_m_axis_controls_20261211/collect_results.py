"""Collect fresh M0–M4 runs, matched comparisons and M4 reproduction checks."""
import hashlib,importlib.util,json,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];FILES=('config.json','history.json','best_test_metrics.json','verification.json')
s=importlib.util.spec_from_file_location('m_axis_collect_queue',HERE/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
COMPARISONS=(('M1','M0'),('M2','M1'),('M3','M0'),('M4','M2'),('M4','M3'),('M4','M0'))


def summarize(rows,refs):
 index={(r['dataset'],r['variant'],r['seed']):r for r in rows};groups=[];pairs=[];checks=[]
 for ds in ('iemocap','meld'):
  for variant in ('M0','M1','M2','M3','M4'):
   done=[r for r in rows if r['dataset']==ds and r['variant']==variant and r['state']=='completed'];full=len(done)==3
   g=dict(dataset=ds,variant=variant,n=len(done),complete=full)
   for key in ('weighted_f1','accuracy','macro_f1'):
    vals=[r[key] for r in done];g[key]=dict(mean=statistics.mean(vals) if full else None,sd=statistics.stdev(vals) if full else None)
   groups.append(g)
  for left,right in COMPARISONS:
   for seed in (0,1,42):
    a,b=index.get((ds,left,seed)),index.get((ds,right,seed))
    if a and b and a['state']==b['state']=='completed':pairs.append(dict(dataset=ds,comparison=left+'-'+right,seed=seed,**{k+'_pp':100*(a[k]-b[k]) for k in ('weighted_f1','accuracy','macro_f1')},class_f1_pp={name:100*(x-y) for name,x,y in zip(a['classes'],a['class_f1'],b['class_f1'])}))
  for ref in refs:
   if ref['dataset']!=ds:continue
   new=index.get((ds,'M4',ref['seed']))
   if new and new['state']=='completed':checks.append(dict(dataset=ds,seed=ref['seed'],fresh_id=new['id'],historical_id=ref['id'],all_metrics_exact=all(new[k]==ref[k] for k in ('weighted_f1','accuracy','macro_f1','class_f1')),fresh_epoch=new['epoch'],historical_epoch=ref['epoch']))
 return dict(runs=rows,reference_runs=refs,groups=groups,paired_comparisons=pairs,M4_reproduction=checks,standard_deviation='sample SD ddof=1; all three seeds required')


def main():
 p=json.loads((HERE/'plan.json').read_text());refpath=HERE/'m4_reference.json';assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['reference_sha256'];refs=json.loads(refpath.read_text())
 script='''from pathlib import Path
import json,hashlib
r=Path(ROOT);s=json.loads((r/'state.json').read_text());a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=s,artifacts=a,reference_sha256=hashlib.sha256(Path(REFERENCE).read_bytes()).hexdigest())))
'''.replace('ROOT',repr(p['root'])).replace('FILES',repr(FILES)).replace('REFERENCE',repr(p['reference_snapshot']))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));state=payload['state'];assert state['state'] in ('completed','failed') and payload['reference_sha256']==p['reference_sha256'];rows=[]
 for name,j in state['jobs'].items():
  row={k:v for k,v in j.items() if k not in ('result','command','environment','verification_command')}
  if j['state']=='completed':
   f=payload['artifacts'][name];q.validate_result(p,j,f['verification.json'],f['config.json']);assert len(f['history.json'])==j['epochs'];assert max(f['history.json'],key=lambda x:x['weighted_f1'])['epoch']==f['best_test_metrics.json']['epoch'];row.update(f['best_test_metrics.json'],classes=f['config.json']['classes'],parameter_count=f['config.json']['parameter_count'])
  rows.append(row)
 summary=summarize(rows,refs);summary.update(state=state['state'],source_commit=state['source_commit']);d=REPO/'results/dialogue_css_m_axis_controls_20261211';d.mkdir(parents=True,exist_ok=True)
 for name,value in [('summary.json',summary),('final_state.json',state)]:(d/name).write_text(json.dumps(value,indent=2)+'\n')
 for name,files in payload['artifacts'].items():
  out=d/'runs'/name;out.mkdir(parents=True,exist_ok=True)
  for name,obj in files.items():(out/name).write_text(json.dumps(obj,indent=2)+'\n')
 lines=['# M轴五组精准消融','', '30组新训练，共2250epochs。M0无中间更新；M1固定I、只保留Value；M2可学习对角；M3可学习非对角；M4完整Signed M。M1–M4保留原Norm/Value/Dropout/残差；M0无M参数，只消耗匹配Dropout随机数。全组保留最终Concat Linear。','', 'IEMOCAP lr5e-4/dropout0.5/modality_dropout0.1；MELD lr6.25e-5/dropout0.4/modality_dropout0。其他原F1-linear配方一致，均无S/类别权重等附加项。','', '| 数据集 | 设置 | Seed | 状态 | 最佳轮 | WF1 | ACC | Macro F1 | 参数量 |','|---|---|---:|---|---:|---:|---:|---:|---:|']
 for r in rows:
  v=[str(r['epoch']),*(f"{r[k]*100:.4f}" for k in ('weighted_f1','accuracy','macro_f1')),str(r['parameter_count'])] if r['state']=='completed' else ['—']*5
  lines.append('| '+' | '.join([r['dataset'],r['variant'],str(r['seed']),r['state'],*v])+' |')
 lines+=['','| 数据集 | 设置 | 完成 | WF1 mean±SD | ACC mean±SD |','|---|---|---:|---:|---:|']
 for g in summary['groups']:
  fmt=lambda k:f"{g[k]['mean']*100:.4f}±{g[k]['sd']*100:.4f}" if g['complete'] else '—'
  lines.append('| '+' | '.join([g['dataset'],g['variant'],str(g['n'])+'/3',fmt('weighted_f1'),fmt('accuracy')])+' |')
 lines+=['','## 配对差值','', '| 数据集 | 比较 | Seed | ΔWF1(pp) | ΔACC(pp) | ΔMacro F1(pp) |','|---|---|---:|---:|---:|---:|']
 for e in summary['paired_comparisons']:lines.append('| '+' | '.join([e['dataset'],e['comparison'],str(e['seed']),*(f"{e[k+'_pp']:+.4f}" for k in ('weighted_f1','accuracy','macro_f1'))])+' |')
 for ds in ('iemocap','meld'):
  done=[r for r in rows if r['dataset']==ds and r['state']=='completed']
  if done:
   lines+=['',f'## {ds} 逐类F1','', '| 设置 | Seed | '+' | '.join(done[0]['classes'])+' |','|---|---:|'+'---:|'*len(done[0]['classes'])]
   for r in done:lines.append('| '+r['variant']+' | '+str(r['seed'])+' | '+' | '.join(f'{x*100:.4f}' for x in r['class_f1'])+' |')
 lines+=['','M4与既有同配方分数的复现核对见summary.json的M4_reproduction；保留不一致，不把旧分数冒充新训练。沿用用户指定Test选轮，不称独立Dev结果。']
 text='\n'.join(lines)+'\n';(d/'README.md').write_text(text);print(text)

if __name__=='__main__':main()
