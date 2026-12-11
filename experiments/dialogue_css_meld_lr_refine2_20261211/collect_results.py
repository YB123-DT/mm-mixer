"""Collect LR-only runs with all matching historical rates and seeds."""
import hashlib,importlib.util,json,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
s=importlib.util.spec_from_file_location('lr_queue_collect',HERE/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
FILES=('config.json','history.json','best_test_metrics.json','verification.json')


def summarize(rows,refs,comparison_lr=.000075):
 groups=[];pairs=[];allrows=refs+rows
 for lr in sorted({r['lr'] for r in allrows}):
  done=[r for r in allrows if r['lr']==lr and r['state']=='completed'];complete=len(done)==3 and {r['seed'] for r in done}=={0,1,42}
  g=dict(lr=lr,n=len(done),complete=complete)
  for key in ('weighted_f1','accuracy','macro_f1'):
   vals=[r[key] for r in done];g[key]=dict(mean=statistics.mean(vals) if complete else None,sd=statistics.stdev(vals) if complete else None)
  groups.append(g)
 base={r['seed']:r for r in refs if r['lr']==comparison_lr};assert set(base)=={0,1,42}
 for r in rows:
  if r['state']=='completed':
   b=base[r['seed']];pairs.append(dict(id=r['id'],seed=r['seed'],lr=r['lr'],reference_id=b['id'],**{k+'_pp':100*(r[k]-b[k]) for k in ('weighted_f1','accuracy','macro_f1')},class_f1_pp={name:100*(x-y) for name,x,y in zip(r['classes'],r['class_f1'],b['class_f1'])}))
 complete=all(g['complete'] for g in groups)
 winner=max(groups,key=lambda g:(g['weighted_f1']['mean'],g['accuracy']['mean'],g['lr']==comparison_lr)) if complete else None
 return dict(runs=rows,reference_runs=refs,groups=groups,paired_comparisons=pairs,selected=winner,complete=complete,standard_deviation='sample SD ddof=1')


def main():
 p=json.loads((HERE/'plan.json').read_text());refpath=REPO/p['reference_summary'];assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['reference_summary_sha256']
 prior=json.loads(refpath.read_text());refs=[r for r in prior['runs']+prior['reference_runs'] if r['dataset']=='meld' and r['variant'] in p['reference_variants']];assert len(refs)==21
 for r in refs:assert r['state']=='completed' and r['dropout']==.4 and r['modality_dropout']==0 and r['synergy_mode']=='none' and not r['class_weight']
 script='''from pathlib import Path
import json,hashlib
r=Path(ROOT);s=json.loads((r/'state.json').read_text());a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=s,artifacts=a,reference_sha256=hashlib.sha256(Path(REFERENCE).read_bytes()).hexdigest())))
'''.replace('ROOT',repr(p['root'])).replace('FILES',repr(FILES)).replace('REFERENCE',repr(p['reference_snapshot']))
 data=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));state=data['state'];assert state['state'] in ('completed','failed') and data['reference_sha256']==p['reference_summary_sha256']
 rows=[]
 for name,j in state['jobs'].items():
  row={k:v for k,v in j.items() if k not in ('result','command','environment','verification_command')}
  if j['state']=='completed':
   f=data['artifacts'][name];q.validate_result(p,j,f['verification.json'],f['config.json']);assert len(f['history.json'])==50
   assert max(f['history.json'],key=lambda r:r['weighted_f1'])['epoch']==f['best_test_metrics.json']['epoch']
   row.update(f['best_test_metrics.json'],classes=f['config.json']['classes'],parameter_count=f['config.json']['parameter_count'])
  rows.append(row)
 summary=summarize(rows,refs);summary.update(state=state['state'],source_commit=state['source_commit'])
 dest=REPO/'results/dialogue_css_meld_lr_refine2_20261211';dest.mkdir(parents=True,exist_ok=True)
 for name,obj in [('summary.json',summary),('final_state.json',state)]:(dest/name).write_text(json.dumps(obj,indent=2)+'\n')
 for name,files in data['artifacts'].items():
  out=dest/'runs'/name;out.mkdir(parents=True,exist_ok=True)
  for name,obj in files.items():(out/name).write_text(json.dumps(obj,indent=2)+'\n')
 lines=['# MELD F1-linear LR第二轮细扫','', '固定dropout0.4、modality_dropout0、BS32段对话、50轮、Cosine；无S/类别权重/其他附加模块。9组新训练，21条同配方历史参考；完整三种子比较，不挑最佳单次。','', '| LR | Seed | 来源 | 最佳轮 | WF1 | ACC | Macro F1 |','|---:|---:|---|---:|---:|---:|---:|']
 for r in sorted(refs+rows,key=lambda r:(r['lr'],r['seed'])):
  fields=[f"{r['lr']:g}",str(r['seed']),'历史参考' if r in refs else r['state']]
  fields+=([str(r['epoch']),*(f"{r[k]*100:.4f}" for k in ('weighted_f1','accuracy','macro_f1'))] if r['state']=='completed' else ['—']*4)
  lines.append('| '+' | '.join(fields)+' |')
 lines+=['','| LR | 完成数 | WF1 mean±SD | ACC mean±SD |','|---:|---:|---:|---:|']
 for g in summary['groups']:
  fmt=lambda k:f"{g[k]['mean']*100:.4f}±{g[k]['sd']*100:.4f}" if g['complete'] else '—'
  lines.append(f"| {g['lr']:g} | {g['n']}/3 | {fmt('weighted_f1')} | {fmt('accuracy')} |")
 lines+=['','选中配方：'+json.dumps(summary['selected'],ensure_ascii=False),'','## 各类F1','', '| LR | Seed | '+' | '.join(refs[0]['classes'])+' |','|---:|---:|'+'---:|'*7]
 for r in sorted(refs+rows,key=lambda r:(r['lr'],r['seed'])):
  if r['state']=='completed':lines.append(f"| {r['lr']:g} | {r['seed']} | "+' | '.join(f'{x*100:.4f}' for x in r['class_f1'])+' |')
 lines+=['','沿用用户指定Test选轮和选配置，属于探索性结果。所有失败、缺失与配对差值保留在summary.json。']
 text='\n'.join(lines)+'\n';(dest/'README.md').write_text(text);print(text)

if __name__=='__main__':main()
