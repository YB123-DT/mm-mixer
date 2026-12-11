"""Collect all order seeds and compare only the prescribed same-seed O0."""
import hashlib,importlib.util,json,statistics,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
spec=importlib.util.spec_from_file_location('order_queue',HERE/'run_grid.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
FILES=('config.json','history.json','best_test_metrics.json','best_test_predictions.json','verification.json')
def main():
 p=json.loads((HERE/'plan.json').read_text());refpath=HERE/'depth2_reference.json';assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['reference_sha256'];refs=json.loads(refpath.read_text())
 script='''import json
from pathlib import Path
root=Path(ROOT);state=json.loads((root/'state.json').read_text());artifacts={}
for name,j in state['jobs'].items():
 if j['state']=='completed':artifacts[name]={f:json.loads((Path(j['output'])/f).read_text()) for f in FILES}
print(json.dumps(dict(state=state,artifacts=artifacts,controls=json.loads((root/'diagnostics/depth_verification.json').read_text()),probes=json.loads((root/'diagnostics/probe_verification.json').read_text()))))
'''.replace('ROOT',repr(p['root'])).replace('FILES',repr(FILES))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));st=payload['state'];assert st['state'] in ['completed','failed'];dest=REPO/'results/dialogue_css_depth_20261211';dest.mkdir(exist_ok=True);rows=[];pairs=[];checks=[];epochs=0
 assert payload['controls']['state']=='verified' and len(payload['controls']['profiles'])==12 and len(payload['controls']['reused_depth2_replays'])==12
 for name,j in st['jobs'].items():
  row={k:v for k,v in j.items() if k not in ['result','command','environment','verification_command']}
  if j['state']=='completed':
   f=payload['artifacts'][name];c=f['config.json'];v=f['verification.json'];h=f['history.json'];b=f['best_test_metrics.json'];pred=f['best_test_predictions.json'];q.validate_result(p,j,v,c);assert len(h)==j['epochs'] and v['selected']==b and v['fresh_prediction_replay_exact'];assert [x['epoch'] for x in h]==list(range(1,j['epochs']+1));assert max(h,key=lambda x:x['weighted_f1'])['epoch']==b['epoch'];assert j['training_returncode']==j['verification_returncode']==0 and j['gpu_index']!=4
   ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed'] and r['block_order']==j['block_order']);rc=json.loads((REPO/ref['local_run']/'config.json').read_text());old_model=dict(rc['model'],block_order=ref['block_order']);assert {k for k in c['model'].keys()|old_model.keys() if c['model'].get(k)!=old_model.get(k)}=={'layers'}
   old_training=dict(rc['training']);old_training.setdefault('nonlinear_up_lr_multiplier',1.);old_training['block_order']=ref['block_order'];assert {k for k in c['training'].keys()|old_training.keys() if c['training'].get(k)!=old_training.get(k)}=={'layers','output'}
   for key in ['pickle_sha256','train_dialogue_ids','test_dialogue_ids','class_weights','normalization']:assert c[key]==rc[key]
   for path,digest in c['source_sha256'].items():assert hashlib.sha256(subprocess.check_output(['git','show',p['source_commit']+':dialogue_mixer/'+path],cwd=REPO)).hexdigest()==digest
   ys=pred['labels'];zs=pred['predictions'];assert len(ys)==j['test_utterances'];cm=[[0]*len(c['classes']) for _ in c['classes']]
   for y,z in zip(ys,zs):cm[y][z]+=1
   supports=[sum(r) for r in cm];f1=[2*cm[i][i]/max(1,supports[i]+sum(r[i] for r in cm)) for i in range(len(cm))];assert abs(sum(a*b for a,b in zip(supports,f1))/sum(supports)-b['weighted_f1'])<1e-12
   out=dest/'runs'/name;out.mkdir(parents=True,exist_ok=True)
   for file,obj in f.items():(out/file).write_text(json.dumps(obj,indent=2)+'\n')
   row.update(b,classes=c['classes'],parameter_count=c['parameter_count']);epochs+=len(h)
   paired=dict(dataset=j['dataset'],variant=j['variant'],block_order=j['block_order'],layers=j['layers'],seed=j['seed'],**{k+'_pp':100*(b[k]-ref[k]) for k in ['weighted_f1','accuracy','macro_f1']})
   paired['class_f1_pp']={n:100*(x-y) for n,x,y in zip(c['classes'],b['class_f1'],ref['class_f1'])}
   pairs.append(paired);checks.append(dict(id=name,exact_replay=True,only_depth_changes=True,source_hashes_verified=True,epochs=len(h)))
  rows.append(row)
 summary=dict(state=st['state'],source_commit=p['source_commit'],reference_runs=refs,runs=rows,paired_comparisons=pairs)
 for file,obj in [('summary.json',summary),('final_state.json',st),('audit.json',dict(state='verified' if len(checks)==24 and epochs==1800 else 'incomplete',checks=checks,epochs=epochs)),('depth_verification.json',payload['controls']),('probe_verification.json',payload['probes'])]:(dest/file).write_text(json.dumps(obj,indent=2)+'\n')
 lines=['# F1-linear层数对照：O0交替与O2全MLD','','复用已有两层O0/O2各三seed，新增深度3/4共24正式运行（1800epochs）。旧RunA容量扫描不是本轮基线。全部沿用既定探索性Test-WF1选轮；固定维度、LR、dropout、modality dropout、batch、优化器和训练轮数，未按层数调参。默认仍O0两层。','','| 顺序 | 深度2 | 深度3 | 深度4 |','|---|---|---|---|','| O0 | LMD/MLD | LMD/MLD/LMD | LMD/MLD/LMD/MLD |','| O2 | MLD/MLD | MLD/MLD/MLD | MLD/MLD/MLD/MLD |','','O0奇偶深度出口顺序不同；O2每层相同，可辅助区分堆叠深度与出口排列。相同深度O0/O2参数量、初始化及构造RNG一致；不同深度容量和计算量增加，不能再称等参比较。新增层的QKV、M矩阵和FFN在实际batch上均收到有限梯度并更新。','','| 数据集 | 层数 | 参数量（O0/O2相同） | 固定真实batch矩阵FLOPs（O0/O2相同） |','|---|---:|---:|---:|']
 for ds in ['iemocap','meld']:
  for depth in [2,3,4]:
   x=next(x for x in payload['controls']['profiles'] if x['dataset']==ds and x['layers']==depth);lines.append(f"| {ds} | {depth} | {x['parameters']} | {x['matrix_flops_profiled_batch']} |")
 lines+=['','FLOPs由torch.profiler在同一两个真实对话的padding batch上统计矩阵/卷积运算，仅用于本轮结构计算对照，不是全Test每话语平均，也不表示运行时相同。每增加一层增加921,146参数。','','固定训练：D256/heads8/FFN4D、Static SignedM、Concat+Linear、无aux/entropy/类别权重/特征标准化/新机制。IEMOCAP lr5e-4/dropout.5/modality_dropout.1/100epochs；MELD lr6.25e-5/dropout.4/modality_dropout0/50epochs；AdamWwd1e-4+cosine；batch32对话。MELD Train+Dev合并保持。','','| 数据集 | 顺序 | 深度 | Seed | WF1 | ACC | MacroF1 | 最佳轮 | 对同顺序深度2 ΔWF1 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for ds in ['iemocap','meld']:
  for order in ['O0','O2']:
   for depth in [2,3,4]:
    source=refs if depth==2 else rows
    for x in sorted((x for x in source if x['dataset']==ds and x['block_order']==order and x['layers']==depth),key=lambda x:x['seed']):
     delta=0. if depth==2 else next(v['weighted_f1_pp'] for v in pairs if v['dataset']==ds and v['block_order']==order and v['layers']==depth and v['seed']==x['seed']);lines.append(f"| {ds} | {order} | {depth} | {x['seed']} | {100*x['weighted_f1']:.4f} | {100*x['accuracy']:.4f} | {100*x['macro_f1']:.4f} | {x['epoch']} | {delta:+.4f} |")
 lines+=['','| 数据集 | 顺序 | 深度 | WF1均值±样本SD | 对同顺序2层 Δ均值 |','|---|---|---:|---:|---:|']
 aggregates=[]
 for ds in ['iemocap','meld']:
  for order in ['O0','O2']:
   base_mean=statistics.mean(x['weighted_f1']*100 for x in refs if x['dataset']==ds and x['block_order']==order)
   for depth in [2,3,4]:
    source=refs if depth==2 else rows;values=[x['weighted_f1']*100 for x in source if x['dataset']==ds and x['block_order']==order and x['layers']==depth]
    assert len(values)==3;mean=statistics.mean(values);sd=statistics.stdev(values);aggregates.append(dict(dataset=ds,block_order=order,layers=depth,mean_wf1=mean,sample_sd=sd,mean_delta_vs_depth2_pp=mean-base_mean));lines.append(f"| {ds} | {order} | {depth} | {mean:.4f}±{sd:.4f} | {mean-base_mean:+.4f} |")
 (dest/'aggregates.json').write_text(json.dumps(aggregates,indent=2)+'\n')
 lines+=['','本轮固定配方下，三层O0/O2在两个数据集的均值都低于同顺序两层。四层O0的IEMOCAP均值+0.2031点、MELD +0.0387点，但IEMOCAP seed1/42下降，增益集中在seed0；四层O2的IEMOCAP/MELD均值分别下降0.5611/0.0533点。最高单seed达到IEMOCAP72.3472、MELD66.7119，不应拿这两个单独最好数代替三seed比较。每加一层多921146参数，本轮不支持直接把更深模型设为统一默认。不能据固定LR/dropout的一轮比较断言任何更深配方都无效；未额外调参。']
 for ds in ['iemocap','meld']:
  classes=next(x['classes'] for x in rows if x['dataset']==ds);lines+=['',f'逐类F1 — {ds}','','| 顺序 | 深度 | Seed | '+' | '.join(classes)+' |','|---|---:|---:|'+'---:|'*len(classes)]
  for order in ['O0','O2']:
   for depth in [2,3,4]:
    source=refs if depth==2 else rows
    for x in sorted((x for x in source if x['dataset']==ds and x['block_order']==order and x['layers']==depth),key=lambda x:x['seed']):lines.append('| '+order+' | '+str(depth)+' | '+str(x['seed'])+' | '+' | '.join(f'{100*v:.4f}' for v in x['class_f1'])+' |')
 lines+=['','核验：depth_verification.json含12种实际深度/顺序trace、同深度初始化与参数/FLOP核对、额外层的实际梯度/更新，以及复用的12个两层checkpoint精确Test重放。probe_verification.json含8个变体×数据集实际特征两轮训练/重载。audit.json核对全部24正式运行和1800轮；每个run保留配置、完整history、最佳预测、逐类指标与fresh重载证据。权重仅留biggpu。','',f"源码commit `{p['source_commit']}`；服务器root `{p['root']}`；tmux `mm_depth_20261211`。没有自动切换主模型。"]
 (dest/'README.md').write_text('\n'.join(lines).rstrip()+'\n');print('\n'.join(lines[:85]))
if __name__=='__main__':main()
