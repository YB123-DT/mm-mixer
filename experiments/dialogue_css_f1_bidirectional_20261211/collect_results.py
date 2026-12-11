"""Collect current F1-linear bidirectional seeds with matched M4 references and verification evidence."""
import hashlib,importlib.util,json,math,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
spec=importlib.util.spec_from_file_location('m5_collect_queue',HERE.parent/'dialogue_css_m_axis_controls_20261211/run_grid.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
FILES=('config.json','history.json','best_test_metrics.json','verification.json')

def main():
 p=json.loads((HERE/'plan.json').read_text());refpath=HERE/'m4_reference.json'
 assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['reference_sha256']
 refs=json.loads(refpath.read_text())
 script='''import json
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text());a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=s,artifacts=a)))
'''.replace('ROOT',repr(p['root'])).replace('FILES',repr(FILES))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True))
 st=payload['state'];assert st['state'] in ('completed','failed')
 dest=REPO/'results/dialogue_css_f1_bidirectional_20261211';dest.mkdir(parents=True,exist_ok=True)
 rows=[];pairs=[];checks=[];total=0
 for name,j in st['jobs'].items():
  row={k:v for k,v in j.items() if k not in ('result','command','environment','verification_command')}
  if j['state']=='completed':
   f=payload['artifacts'][name];c=f['config.json'];v=f['verification.json'];h=f['history.json'];b=f['best_test_metrics.json']
   q.validate_result(p,j,v,c);assert len(h)==j['epochs'] and [x['epoch'] for x in h]==list(range(1,j['epochs']+1))
   peak=max(h,key=lambda x:x['weighted_f1']);assert v['selected']==b and peak['epoch']==b['epoch']
   assert all(peak[k]==b[k] for k in ('weighted_f1','accuracy','macro_f1','class_f1'))
   assert v['state']=='verified' and v['fresh_prediction_replay_exact'] and v['lr_schedule_verified'] and v['class_weight_verified']
   assert j['training_returncode']==j['verification_returncode']==0 and j['gpu_index']!=4
   for path,digest in c['source_sha256'].items():
    assert hashlib.sha256(subprocess.check_output(['git','show',p['source_commit']+':dialogue_mixer/'+path],cwd=REPO)).hexdigest()==digest
   ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed'])
   rc=json.loads((REPO/'results/dialogue_css_m_axis_controls_20261211/runs'/ref['id']/'config.json').read_text())
   assert {k for k in c['model'].keys()|rc['model'].keys() if c['model'].get(k)!=rc['model'].get(k)}=={'causal'}
   old_training=dict(rc['training']);old_training.setdefault('nonlinear_up_lr_multiplier',1.)
   assert {k for k in c['training'].keys()|old_training.keys() if c['training'].get(k)!=old_training.get(k)}=={'causal','output'}
   assert c['parameter_count']==rc['parameter_count']
   for k in ['pickle_sha256','train_dialogue_ids','test_dialogue_ids','class_weights','normalization']:assert c[k]==rc[k]
   out=dest/'runs'/name;out.mkdir(parents=True,exist_ok=True)
   for file,obj in f.items():(out/file).write_text(json.dumps(obj,indent=2)+'\n')
   row.update(b,classes=c['classes'],parameter_count=c['parameter_count']);total+=len(h)
   pairs.append(dict(dataset=j['dataset'],seed=j['seed'],comparison='BI-M4',**{k+'_pp':100*(b[k]-ref[k]) for k in ['weighted_f1','accuracy','macro_f1']},class_f1_pp={n:100*(a-z) for n,a,z in zip(c['classes'],b['class_f1'],ref['class_f1'])}))
   checks.append(dict(id=name,state='passed',epochs=len(h),fresh_prediction_replay_exact=True,source_hashes_verified=True,only_causal_changes_with_same_parameters=True))
  rows.append(row)
 summary=dict(state=st['state'],source_commit=p['source_commit'],runs=rows,reference_runs=refs,paired_comparisons=pairs)
 for name,obj in [('summary.json',summary),('final_state.json',st),('audit.json',dict(state='passed' if len(checks)==6 and total==450 else 'incomplete',checks=checks,epochs=total))]:
  (dest/name).write_text(json.dumps(obj,indent=2)+'\n')
 lines=['# 当前F1-linear：双向与因果对照','','沿用既定探索性Test峰值WF1选轮。因果M4为已验证同配方参考，BI为本次双向新训练。只有causal开关不同，参数数量相同；双向使用额外未来信息，结果不混入因果公平榜。','','| 数据集 | 设置 | Seed | WF1 | ACC | Macro F1 | 最佳轮 |','|---|---|---:|---:|---:|---:|---:|']
 for ds in ('iemocap','meld'):
  for variant,data in [('M4',refs),('BI',rows)]:
   for r in sorted((r for r in data if r['dataset']==ds and r['state']=='completed'),key=lambda x:x['seed']):
    lines.append('| '+' | '.join([ds,variant,str(r['seed']),*(f'{r[k]*100:.4f}' for k in ['weighted_f1','accuracy','macro_f1']),str(r['epoch'])])+' |')
 lines+=['','| 数据集 | Seed | BI−M4 ΔWF1 | ΔACC | ΔMacro F1 |','|---|---:|---:|---:|---:|']
 for r in pairs:lines.append('| '+' | '.join([r['dataset'],str(r['seed']),*(f'{r[k+"_pp"]:+.4f}' for k in ['weighted_f1','accuracy','macro_f1'])])+' |')
 for ds in ('iemocap','meld'):
  done=[r for r in rows if r['dataset']==ds and r['state']=='completed']
  if len(done)==3:
   vals=[r['weighted_f1']*100 for r in done];lines+=['',f'{ds}: BI WF1 {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}（sample SD）。']
  if done:
   lines+=['','| '+ds+' 设置 | Seed | '+' | '.join(done[0]['classes'])+' |','|---|---:|'+'---:|'*len(done[0]['classes'])]
   for variant,data in [('M4',refs),('BI',done)]:
    for r in sorted((r for r in data if r['dataset']==ds),key=lambda x:x['seed']):
     lines.append('| '+variant+' | '+str(r['seed'])+' | '+' | '.join(f'{v*100:.4f}' for v in r['class_f1'])+' |')
 text='\n'.join(lines)+'\n';(dest/'README.md').write_text(text);print(text)

if __name__=='__main__':main()
