"""Collect all staged runs, selected recipes and matched per-seed comparisons."""
import argparse,hashlib,importlib.util,json,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
FILES=('config.json','history.json','best_test_metrics.json','verification.json')
s=importlib.util.spec_from_file_location('rsqueue_collect',HERE/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)


def summarize(rows,refs,state):
 allrows=refs+rows;index={r['id']:r for r in allrows};groups=[];pairs=[]
 for dataset,variant in dict.fromkeys((r['dataset'],r['variant']) for r in allrows):
  done=[r for r in allrows if r['dataset']==dataset and r['variant']==variant and r['state']=='completed']
  full=len(done)==3 and {r['seed'] for r in done}=={0,1,42}
  group=dict(dataset=dataset,variant=variant,n=len(done),complete=full)
  for metric in ('weighted_f1','accuracy','macro_f1'):
   vals=[r[metric] for r in done];group[metric]=dict(mean=statistics.mean(vals) if full else None,sd=statistics.stdev(vals) if full else None)
  if full:group['class_f1']={name:dict(mean=statistics.mean(r['class_f1'][i] for r in done),sd=statistics.stdev(r['class_f1'][i] for r in done)) for i,name in enumerate(done[0]['classes'])}
  groups.append(group)
 for row in rows:
  if row['state']!='completed':continue
  if row['stage']<=1:base=next(r for r in refs if r['dataset']==row['dataset'] and r['seed']==row['seed'])
  elif row['stage']==2:
   chosen=state['base_selection']['selected'][row['dataset']];base=index[next(r['id'] for r in chosen['runs'] if r['seed']==row['seed'])]
  else:
   chosen=state['synergy_selection']['selected']['datasets'][row['dataset']];base=index[next(r['id'] for r in chosen['runs'] if r['seed']==row['seed'])]
  pairs.append(dict(id=row['id'],dataset=row['dataset'],variant=row['variant'],seed=row['seed'],stage=row['stage'],reference_id=base['id'],
     **{metric+'_pp':100*(row[metric]-base[metric]) for metric in ('weighted_f1','accuracy','macro_f1')},
     class_f1_pp={name:100*(x-y) for name,x,y in zip(row['classes'],row['class_f1'],base['class_f1'])}))
 return groups,pairs


def collect(plan,state,artifacts,refs):
 rows=[]
 for name,j in state['jobs'].items():
  r={k:v for k,v in j.items() if k not in ('result','command','environment','verification_command')}
  if j['state']=='completed':
   f=artifacts[name];q.validate_result(plan,j,f['verification.json'],f['config.json']);assert f['config.json']['source_commit']==state['source_commit']
   assert len(f['history.json'])==j['epochs'] and max(f['history.json'],key=lambda x:x['weighted_f1'])['epoch']==f['best_test_metrics.json']['epoch']
   r.update(f['best_test_metrics.json'],classes=f['config.json']['classes'],parameter_count=f['config.json']['parameter_count'])
  rows.append(r)
 if 'base_selection' in state:assert q.select_bases(plan,list(state['jobs'].values()),refs)==state['base_selection']
 if 'synergy_selection' in state:assert q.select_synergy(plan,list(state['jobs'].values()),state['base_selection'])==state['synergy_selection']
 groups,pairs=summarize(rows,refs,state)
 return dict(state=state['state'],runs=rows,reference_runs=refs,groups=groups,paired_comparisons=pairs,
             base_selection=state.get('base_selection'),synergy_selection=state.get('synergy_selection'),
             seeds=plan['seeds'],standard_deviation='sample SD ddof=1; complete three-seed groups only',source_commit=state['source_commit'])


def render(s):
 lines=['# F1-linear：正则、S槽、幂次权重分阶段结果','',f"状态：{s['state']}。计划63组新训练、4050epochs；历史F1-linear参考6条。全部seed0/1/42，保留所有反转与失败。",'',
        '## 单独种子','', '| 数据集 | 阶段 | 设置 | Seed | 状态 | Dropout | LR | 模态Dropout | S模式 | ρ | 最佳轮 | WF1 | ACC | Macro F1 |','|---|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
 for r in s['reference_runs']+s['runs']:
  done=r['state']=='completed';vals=[r.get('epoch'),*(r.get(k,0)*100 for k in ('weighted_f1','accuracy','macro_f1'))] if done else [None]*4
  fmt=lambda x:'—' if x is None else (f'{x:.4f}' if isinstance(x,float) else str(x))
  recipe=[r.get('dropout',.5),r.get('lr'),r.get('modality_dropout',.1),r.get('synergy_mode','none'),r.get('class_weight_power')]
  lines.append('| '+' | '.join([r['dataset'],str(r.get('stage','ref')),r['variant'],str(r['seed']),r['state'],*(fmt(x) for x in recipe),*(fmt(x) for x in vals)])+' |')
 lines+=['','## 完整三种子 mean±sample SD','', '| 数据集 | 设置 | 完成数 | WF1 | ACC | Macro F1 |','|---|---|---:|---:|---:|---:|']
 for g in s['groups']:
  fmt=lambda k:f"{g[k]['mean']*100:.4f}±{g[k]['sd']*100:.4f}" if g['complete'] else '—'
  lines.append('| '+' | '.join([g['dataset'],g['variant'],str(g['n'])+'/3',*(fmt(k) for k in ('weighted_f1','accuracy','macro_f1'))])+' |')
 for key in ('base_selection','synergy_selection'):
  if s[key]:lines+=['',f'## {key}','', '```json',json.dumps(s[key],ensure_ascii=False,indent=2),'```']
 lines+=['','## 同种子匹配配方差值','', '| 数据集 | 设置 | Seed | 参考run | ΔWF1(pp) | ΔACC(pp) | ΔMacro F1(pp) |','|---|---|---:|---|---:|---:|---:|']
 for p in s['paired_comparisons']:lines.append('| '+' | '.join([p['dataset'],p['variant'],str(p['seed']),p['reference_id'],*(f"{p[k+'_pp']:+.4f}" for k in ('weighted_f1','accuracy','macro_f1'))])+' |')
 for ds in ('iemocap','meld'):
  done=[r for r in s['reference_runs']+s['runs'] if r['dataset']==ds and r['state']=='completed']
  if not done:continue
  names=done[0]['classes'];lines+=['',f'## {ds} 每类F1','', '| 设置 | Seed | '+' | '.join(names)+' |','|---|---:|'+'---:|'*len(names)]
  for r in done:lines.append('| '+r['variant']+' | '+str(r['seed'])+' | '+' | '.join(f'{x*100:.4f}' for x in r['class_f1'])+' |')
 lines+=['','按用户指定Test选轮及完整3seed选配置，属于探索性对照。Private S改变原TAV交互，不称为初始等价增量。S_noL/S_L用于容量与时间轨道对照；不把跨模态输入删除差值解释为已证明的M污染。全部选中配方、源代码、失败/缺失及逐类差值保存在JSON。']
 return '\n'.join(lines)+'\n'


def main():
 a=argparse.ArgumentParser();a.add_argument('--allow-running',action='store_true');args=a.parse_args();plan=json.loads((HERE/'plan.json').read_text())
 refpath=REPO/plan['raw_reference_summary'];assert hashlib.sha256(refpath.read_bytes()).hexdigest()==plan['raw_reference_sha256']
 refs=[r for r in json.loads(refpath.read_text())['runs'] if r['variant']=='F1_linear'];assert len(refs)==6
 script='''import json,hashlib
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text());a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps({'state':s,'artifacts':a,'reference_sha256':hashlib.sha256(Path(REFERENCE).read_bytes()).hexdigest()}))
'''.replace('ROOT',repr(plan['root'])).replace('FILES',repr(FILES)).replace('REFERENCE',repr(plan['raw_reference_snapshot']))
 data=json.loads(subprocess.check_output(['ssh','biggpu',plan['python'],'-'],input=script,text=True));assert data['reference_sha256']==plan['raw_reference_sha256']
 if not args.allow_running:assert data['state']['state'] in ('completed','failed')
 summary=collect(plan,data['state'],data['artifacts'],refs);dest=REPO/'results/dialogue_css_regularization_synergy_20261211';dest.mkdir(parents=True,exist_ok=True)
 for name,obj in [('summary.json',summary),('final_state.json',data['state'])]:(dest/name).write_text(json.dumps(obj,indent=2)+'\n')
 for name,files in data['artifacts'].items():
  p=dest/'runs'/name;p.mkdir(parents=True,exist_ok=True)
  for name,obj in files.items():(p/name).write_text(json.dumps(obj,indent=2)+'\n')
 text=render(summary);(dest/'README.md').write_text(text);print(text)

if __name__=='__main__':main()
