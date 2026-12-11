"""Archive the twelve nonlinear M runs, learned bases and matched M4 results."""
import hashlib,importlib.util,json,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
spec=importlib.util.spec_from_file_location('nonlinear_queue',HERE.parent/'dialogue_css_m_axis_controls_20261211/run_grid.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
FILES=('config.json','history.json','best_test_metrics.json','verification.json','nonlinear_diagnostics.json')
def main():
 p=json.loads((HERE/'plan.json').read_text());refpath=HERE/'m4_reference.json'
 assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['reference_sha256'];refs=json.loads(refpath.read_text()); nonref=HERE/'nonlinear_reference.json'; assert hashlib.sha256(nonref.read_bytes()).hexdigest()==p['nonlinear_reference_sha256']; nonlinear_refs=json.loads(nonref.read_text())
 script='''import json
from pathlib import Path
r=Path(ROOT);s=json.loads((r/'state.json').read_text());a={}
for name,j in s['jobs'].items():
 if j['state']=='completed':a[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=s,artifacts=a)))
'''.replace('ROOT',repr(p['root'])).replace('FILES',repr(FILES))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));st=payload['state'];assert st['state'] in ('completed','failed')
 dest=REPO/'results/dialogue_css_m_axis_up_lr_20261211';dest.mkdir(parents=True,exist_ok=True);rows=[];pairs=[];lr_pairs=[];checks=[];total=0
 for name,j in st['jobs'].items():
  row={k:v for k,v in j.items() if k not in ('result','command','environment','verification_command')}
  if j['state']=='completed':
   f=payload['artifacts'][name];c=f['config.json'];v=f['verification.json'];h=f['history.json'];b=f['best_test_metrics.json'];n=f['nonlinear_diagnostics.json']
   q.validate_result(p,j,v,c);assert len(h)==j['epochs'] and [x['epoch'] for x in h]==list(range(1,j['epochs']+1))
   peak=max(h,key=lambda x:x['weighted_f1']);assert v['selected']==b and peak['epoch']==b['epoch']
   assert all(peak[k]==b[k] for k in ('weighted_f1','accuracy','macro_f1','class_f1'))
   assert v['state']=='verified' and all(v[k] for k in ['fresh_prediction_replay_exact','lr_schedule_verified','class_weight_verified','nonlinear_output_weights_updated','nonlinear_up_lr_groups_verified'])
   assert j['training_returncode']==j['verification_returncode']==0 and j['gpu_index']!=4
   assert n['state']=='verified' and n['mode']==j['m_axis_variant'] and len(n['blocks'])==2
   assert all(z['matrices']['up']['initial_norm']==0 and z['matrices']['up']['norm']>0 and z['matrices']['mixer']['change_norm']>0 for z in n['blocks'])
   for path,digest in c['source_sha256'].items():
    assert hashlib.sha256(subprocess.check_output(['git','show',p['source_commit']+':dialogue_mixer/'+path],cwd=REPO)).hexdigest()==digest
   ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed'])
   rc=json.loads((REPO/'results/dialogue_css_m_axis_controls_20261211/runs'/ref['id']/'config.json').read_text())
   assert {k for k in c['model'].keys()|rc['model'].keys() if c['model'].get(k)!=rc['model'].get(k)}=={'m_axis_variant'}
   assert {k for k in c['training'].keys()|rc['training'].keys() if c['training'].get(k)!=rc['training'].get(k)}=={'m_axis_variant','output','nonlinear_up_lr_multiplier'}
   assert c['parameter_count']==rc['parameter_count']+q.parameter_delta(j)
   for k in ['pickle_sha256','train_dialogue_ids','test_dialogue_ids','class_weights','normalization']:assert c[k]==rc[k]
   out=dest/'runs'/name;out.mkdir(parents=True,exist_ok=True)
   for file,obj in f.items():(out/file).write_text(json.dumps(obj,indent=2)+'\n')
   row.update(b,classes=c['classes'],parameter_count=c['parameter_count']);total+=len(h)
   pairs.append(dict(dataset=j['dataset'],seed=j['seed'],variant=j['variant'],comparison=j['variant']+'-M4',**{k+'_pp':100*(b[k]-ref[k]) for k in ['weighted_f1','accuracy','macro_f1']},class_f1_pp={n:100*(a-z) for n,a,z in zip(c['classes'],b['class_f1'],ref['class_f1'])}))
   nr=next(r for r in nonlinear_refs if r['dataset']==j['dataset'] and r['seed']==j['seed'] and r['variant']==j['variant'])
   nc=json.loads((REPO/'results/dialogue_css_m_axis_nonlinear_20261211/runs'/nr['id']/'config.json').read_text())
   assert c['model']==nc['model'] and c['parameter_count']==nc['parameter_count']
   assert {k for k in c['training'].keys()|nc['training'].keys() if c['training'].get(k)!=nc['training'].get(k)}=={'output','nonlinear_up_lr_multiplier'}
   lr_pairs.append(dict(dataset=j['dataset'],seed=j['seed'],variant=j['variant'],comparison='up10-up1',**{k+'_pp':100*(b[k]-nr[k]) for k in ['weighted_f1','accuracy','macro_f1']},class_f1_pp={n:100*(a-z) for n,a,z in zip(c['classes'],b['class_f1'],nr['class_f1'])}))
   checks.append(dict(id=name,state='passed',epochs=len(h),fresh_prediction_replay_exact=True,source_hashes_verified=True,matched_recipe_and_expected_parameters=True,branch_output_weights_updated=True))
  rows.append(row)
 summary=dict(state=st['state'],source_commit=p['source_commit'],runs=rows,reference_runs=refs,nonlinear_reference_runs=nonlinear_refs,paired_comparisons=pairs,up_lr_paired_comparisons=lr_pairs)
 for name,obj in [('summary.json',summary),('final_state.json',st),('audit.json',dict(state='passed' if len(checks)==12 and total==900 else 'incomplete',checks=checks,epochs=total))]:(dest/name).write_text(json.dumps(obj,indent=2)+'\n')
 lines=['# M轴非线性输出矩阵学习率×10','','沿用既定探索性Test峰值WF1选轮。只提高W2学习率为10倍，其余不变。主要对照为同架构倍率1的上一批12组；M4六组另作参考。本次12组900epochs。','','| 数据集 | 设置 | Seed | WF1 | ACC | Macro F1 | 最佳轮 |','|---|---|---:|---:|---:|---:|---:|']
 for ds in ('iemocap','meld'):
  for variant,data in [('M4',refs),('M_GELU',rows),('M_SwiGLU',rows)]:
   for r in sorted((r for r in data if r['dataset']==ds and r['variant']==variant and r['state']=='completed'),key=lambda x:x['seed']):lines.append('| '+' | '.join([ds,variant,str(r['seed']),*(f'{r[k]*100:.4f}' for k in ['weighted_f1','accuracy','macro_f1']),str(r['epoch'])])+' |')
 lines+=['','| 数据集 | 设置−M4 | Seed | ΔWF1 | ΔACC | ΔMacro F1 |','|---|---|---:|---:|---:|---:|']
 for r in pairs:lines.append('| '+' | '.join([r['dataset'],r['comparison'],str(r['seed']),*(f'{r[k+"_pp"]:+.4f}' for k in ['weighted_f1','accuracy','macro_f1'])])+' |')
 lines+=['','| 数据集 | 支路 | Seed | up10−up1 ΔWF1 | ΔACC | ΔMacro F1 |','|---|---|---:|---:|---:|---:|']
 for r in lr_pairs:lines.append('| '+' | '.join([r['dataset'],r['variant'],str(r['seed']),*(f'{r[k+"_pp"]:+.4f}' for k in ['weighted_f1','accuracy','macro_f1'])])+' |')
 for ds in ('iemocap','meld'):
  for variant in ('M_GELU','M_SwiGLU'):
   done=[r for r in rows if r['dataset']==ds and r['variant']==variant and r['state']=='completed']
   if len(done)==3:
    vals=[r['weighted_f1']*100 for r in done];lines+=['',f'{ds} {variant}: WF1 {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}（sample SD）。']
  done=[r for r in rows if r['dataset']==ds and r['state']=='completed']
  if done:
   lines+=['','| '+ds+' 设置 | Seed | '+' | '.join(done[0]['classes'])+' |','|---|---:|'+'---:|'*len(done[0]['classes'])]
   for r in [x for x in refs if x['dataset']==ds]+done:lines.append('| '+r['variant']+' | '+str(r['seed'])+' | '+' | '.join(f'{v*100:.4f}' for v in r['class_f1'])+' |')
 lines+=['','每组nonlinear_diagnostics.json保存两Block学到的W_lin、down/up及SwiGLU gate矩阵，以及相对同seed初始权重的更新量。没有把learned basis直接解释为已验证的反语或噪声检测机制。']
 text='\n'.join(lines)+'\n';(dest/'README.md').write_text(text);print(text)
if __name__=='__main__':main()
