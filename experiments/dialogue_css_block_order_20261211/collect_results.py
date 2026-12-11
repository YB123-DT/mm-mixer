"""Collect all order seeds and compare only the prescribed same-seed O0."""
import hashlib,importlib.util,json,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
spec=importlib.util.spec_from_file_location('order_queue',HERE/'run_grid.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
FILES=('config.json','history.json','best_test_metrics.json','best_test_predictions.json','verification.json')
def main():
 p=json.loads((HERE/'plan.json').read_text());refpath=HERE/'m4_reference.json';assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['reference_sha256'];refs=json.loads(refpath.read_text())
 script='''import json
from pathlib import Path
root=Path(ROOT);state=json.loads((root/'state.json').read_text());artifacts={}
for name,j in state['jobs'].items():
 if j['state']=='completed':artifacts[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=state,artifacts=artifacts,controls=json.loads((root/'diagnostics/order_verification.json').read_text()),probes=json.loads((root/'diagnostics/probe_verification.json').read_text()))))
'''.replace('ROOT',repr(p['root'])).replace('FILES',repr(FILES))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));st=payload['state'];assert st['state'] in ['completed','failed'];dest=REPO/'results/dialogue_css_block_order_20261211';dest.mkdir(exist_ok=True);rows=[];pairs=[];checks=[];epochs=0
 assert payload['controls']['state']=='verified' and len(payload['controls']['orders'])==8 and len(payload['controls']['reused_O0_replays'])==6
 for name,j in st['jobs'].items():
  row={k:v for k,v in j.items() if k not in ['result','command','environment','verification_command']}
  if j['state']=='completed':
   f=payload['artifacts'][name];c=f['config.json'];v=f['verification.json'];h=f['history.json'];b=f['best_test_metrics.json'];pred=f['best_test_predictions.json'];q.validate_result(p,j,v,c);assert len(h)==j['epochs'] and v['selected']==b and v['fresh_prediction_replay_exact'];assert [x['epoch'] for x in h]==list(range(1,j['epochs']+1));assert max(h,key=lambda x:x['weighted_f1'])['epoch']==b['epoch'];assert j['training_returncode']==j['verification_returncode']==0 and j['gpu_index']!=4
   ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed']);rc=json.loads((REPO/'results/dialogue_css_m_axis_controls_20261211/runs'/f"{j['dataset']}_M4_seed{j['seed']}"/'config.json').read_text());old_model=dict(rc['model'],block_order='O0');assert {k for k in c['model'].keys()|old_model.keys() if c['model'].get(k)!=old_model.get(k)}=={'block_order'}
   old_training=dict(rc['training']);old_training.setdefault('nonlinear_up_lr_multiplier',1.);old_training['block_order']='O0';assert {k for k in c['training'].keys()|old_training.keys() if c['training'].get(k)!=old_training.get(k)}=={'block_order','output'}
   for key in ['pickle_sha256','train_dialogue_ids','test_dialogue_ids','class_weights','normalization','parameter_count']:assert c[key]==rc[key]
   for path,digest in c['source_sha256'].items():assert hashlib.sha256(subprocess.check_output(['git','show',p['source_commit']+':dialogue_mixer/'+path],cwd=REPO)).hexdigest()==digest
   ys=pred['labels'];zs=pred['predictions'];assert len(ys)==j['test_utterances'];cm=[[0]*len(c['classes']) for _ in c['classes']]
   for y,z in zip(ys,zs):cm[y][z]+=1
   supports=[sum(r) for r in cm];f1=[2*cm[i][i]/max(1,supports[i]+sum(r[i] for r in cm)) for i in range(len(cm))];assert abs(sum(a*b for a,b in zip(supports,f1))/sum(supports)-b['weighted_f1'])<1e-12
   out=dest/'runs'/name;out.mkdir(parents=True,exist_ok=True)
   for file,obj in f.items():(out/file).write_text(json.dumps(obj,indent=2)+'\n')
   row.update(b,classes=c['classes'],parameter_count=c['parameter_count']);epochs+=len(h)
   paired=dict(dataset=j['dataset'],variant=j['variant'],seed=j['seed'],**{k+'_pp':100*(b[k]-ref[k]) for k in ['weighted_f1','accuracy','macro_f1']})
   paired['class_f1_pp']={n:100*(x-y) for n,x,y in zip(c['classes'],b['class_f1'],ref['class_f1'])}
   pairs.append(paired);checks.append(dict(id=name,exact_replay=True,only_order_changes=True,source_hashes_verified=True,epochs=len(h)))
  rows.append(row)
 summary=dict(state=st['state'],source_commit=p['source_commit'],reference_runs=refs,runs=rows,paired_comparisons=pairs)
 for file,obj in [('summary.json',summary),('final_state.json',st),('audit.json',dict(state='verified' if len(checks)==18 and epochs==1350 else 'incomplete',checks=checks,epochs=epochs)),('order_verification.json',payload['controls']),('probe_verification.json',payload['probes'])]:(dest/file).write_text(json.dumps(obj,indent=2)+'\n')
 lines=['# 两层L/M执行顺序：O0–O3','','O0复用当前因果M4六个已验证checkpoint；O1/O2/O3为本次18组新训练（1350epochs）。全部使用既定探索性最高Test WF1选轮；不根据结果追加调参或默认换主模型。','','| 设置 | 两层顺序 | 展开 |','|---|---|---|','| O0 | LMD + MLD | L1 M1 D1 M2 L2 D2 |','| O1 | LMD + LMD | L1 M1 D1 L2 M2 D2 |','| O2 | MLD + MLD | M1 L1 D1 M2 L2 D2 |','| O3 | MLD + LMD | M1 L1 D1 L2 M2 D2 |','','唯一模型配置变化是block_order；数据/切分/特征/初始化/参数量/超参/预算全部配对一致。四组同seed初始state和构造RNG逐位一致；固定真实batch的torch.profiler矩阵FLOPs计数相同。相同FLOPs不保证运行时相同。','','| 数据集 | 参数量（四组相同） | 两个真实对话batch矩阵FLOPs（四组相同） |','|---|---:|---:|']
 for ds in ['iemocap','meld']:
  x=next(r for r in payload['controls']['orders'] if r['dataset']==ds);lines.append(f"| {ds} | {x['parameters']} | {x['matrix_flops_profiled_batch']} |")
 lines+=['','固定配方：dim256/layers2/heads8/FFN4D、Static SignedM、Concat+Linear、无aux/entropy/类别权重/标准化/新增机制。batch32为对话数。IEMOCAP lr5e-4/dropout.5/modality_dropout.1/100epochs；MELD lr6.25e-5/dropout.4/modality_dropout0/50epochs，AdamWwd1e-4+cosine。MELD Train+Dev合并保持。','','| 数据集 | 顺序 | Seed | WF1 | ACC | MacroF1 | 最佳轮 | ΔWF1对同seed O0 |','|---|---|---:|---:|---:|---:|---:|---:|']
 for ds in ['iemocap','meld']:
  for variant in ['O0','O1','O2','O3']:
   source=refs if variant=='O0' else rows
   for row in sorted((r for r in source if r['dataset']==ds and r['state']=='completed' and (variant=='O0' or r['variant']==variant)),key=lambda x:x['seed']):
    delta=0. if variant=='O0' else next(x['weighted_f1_pp'] for x in pairs if x['dataset']==ds and x['variant']==variant and x['seed']==row['seed']);lines.append(f"| {ds} | {variant} | {row['seed']} | {100*row['weighted_f1']:.4f} | {100*row['accuracy']:.4f} | {100*row['macro_f1']:.4f} | {row['epoch']} | {delta:+.4f} |")
 lines+=['','| 数据集 | 顺序 | WF1均值±样本SD | ΔWF1均值对O0 |','|---|---|---:|---:|']
 for ds in ['iemocap','meld']:
  base_mean=statistics.mean(r['weighted_f1']*100 for r in refs if r['dataset']==ds)
  for variant in ['O0','O1','O2','O3']:
   source=refs if variant=='O0' else rows;vals=[r['weighted_f1']*100 for r in source if r['dataset']==ds and r['state']=='completed' and (variant=='O0' or r['variant']==variant)]
   if len(vals)==3:lines.append(f"| {ds} | {variant} | {statistics.mean(vals):.4f}±{statistics.stdev(vals):.4f} | {statistics.mean(vals)-base_mean:+.4f} |")
 lines+=['','结果解读：O1平均变化仅IEMOCAP +0.0272点、MELD +0.0528点。O2两数据集均值略升（+0.1563/+0.0779点），但IEMOCAP seed1下降0.3488点；MELD O2 seed0仅+0.0042点。O3的MELD三seed均升，但IEMOCAP两个seed下降、均值下降0.2301点。没有自动替换默认模型，不据本轮探索性Test选轮比较宣称显著或普遍优越。']
 for ds in ['iemocap','meld']:
  names=next(r['classes'] for r in rows if r['dataset']==ds and r['state']=='completed');lines+=['',f'逐类F1 — {ds}','','| 顺序 | Seed | '+' | '.join(names)+' |','|---|---:|'+'---:|'*len(names)]
  for variant in ['O0','O1','O2','O3']:
   source=refs if variant=='O0' else rows
   for row in sorted((r for r in source if r['dataset']==ds and r['state']=='completed' and (variant=='O0' or r['variant']==variant)),key=lambda x:x['seed']):lines.append('| '+variant+' | '+str(row['seed'])+' | '+' | '.join(f'{100*v:.4f}' for v in row['class_f1'])+' |')
 lines+=['','证据：order_verification.json含四种实际hook流、初始化/RNG/矩阵FLOPs以及全部六个O0精确Test重放；probe_verification.json含六组实际特征两轮训练/重载；audit.json核对18正式运行与每轮历史。summary.json保留所有配对逐类变化；runs/含配置、每轮指标、选中预测和重载证明。权重仅留biggpu。','',f"训练source commit：`{p['source_commit']}`；服务器root：`{p['root']}`；tmux `mm_block_order_20261211`。默认仍O0。"]
 (dest/'README.md').write_text('\n'.join(lines).rstrip()+'\n');print('\n'.join(lines[:60]))
if __name__=='__main__':main()
