"""Frozen, staged F1-linear regularization/S-slot/power controls."""
import argparse,copy,hashlib,importlib.util,json,math,os,statistics,subprocess,time
from collections import Counter
from pathlib import Path
REFERENCE_SHA256='6034eaef33f9c059bed4fae904a105b0a38b369e541013818fa8c6749a779bbd'
REF=Path(__file__).with_name('extended_queue_reference.py')
if not REF.exists():REF=Path(__file__).parent.parent/'dialogue_css_extended_axes_20261210/run_grid.py'
assert hashlib.sha256(REF.read_bytes()).hexdigest()==REFERENCE_SHA256
spec=importlib.util.spec_from_file_location('staged_resource_reference',REF);resource=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource)
HEALTHY=resource.HEALTHY;TERMINAL=resource.TERMINAL
ids_digest=resource.ids_digest;gpu_status=resource.gpu_status;select_gpu=resource.select_gpu
MODES={'S_noL':'relay_no_l','S_L':'relay_l','S_private':'private_l'}


def make_jobs(plan):
 jobs=[]
 def add(stage,variant,dataset,seed,dropout=None,lr=None,md=None,mode='none',rho=None):
  data=plan['datasets'][dataset]
  jobs.append(dict(id=f'{dataset}_{variant}_seed{seed}',stage=stage,variant=variant,dataset=dataset,seed=seed,state='queued',
      **data,dim=256,dropout=dropout,modality_dropout=md,synergy_mode=mode,class_weight=rho is not None,class_weight_power=rho))
  jobs[-1]['lr']=lr
 for seed in plan['seeds']:
  for ds in ('iemocap','meld'):add(0,'MD0',ds,seed,.5,plan['datasets'][ds]['lr'],0.)
 for drop in plan['meld_dropout_grid']:
  for lr in plan['meld_lr_grid']:
   for seed in plan['seeds']:add(1,f'D{round(drop*100)}_LR{round(lr*1e4)}','meld',seed,drop,lr,0.)
 for name,mode in MODES.items():
  for seed in plan['seeds']:
   for ds in ('iemocap','meld'):add(2,name,ds,seed,mode=mode)
 for rho in plan['rho_values']:
  for seed in plan['seeds']:
   for ds in ('iemocap','meld'):add(3,f'R{round(rho*100):03}',ds,seed,mode=None,rho=rho)
 return jobs


def delta_parameters(job):
 mode=job['synergy_mode']
 if mode=='none':return 0
 assert mode in MODES.values()
 return (14 if mode=='relay_no_l' else 46)+256*len(job['classes'])


def build_command(plan,job,output):
 assert all(job[k] is not None for k in ('lr','dropout','modality_dropout','synergy_mode'))
 cmd=[plan['python'],'-u','-m','dialogue_mixer','train','--dataset',job['dataset'],'--pickle',job['pickle'],
      '--output',str(output),'--device','cuda:0','--server','biggpu','--seed',str(job['seed']),
      '--epochs',str(job['epochs']),'--batch-size','32','--lr',str(job['lr']),'--dim','256','--dropout',str(job['dropout']),
      '--modality-dropout',str(job['modality_dropout']),'--synergy-mode',job['synergy_mode'],
      '--causal','--selection','test','--separate-auxiliary-mask','--auxiliary-context','projection',
      '--temporal-axis','--speaker-decoupling','--temporal-modalities','tav','--no-auxiliary-supervision',
      '--no-auxiliary-entropy','--router-entropy','none','--fusion-entropy','none','--no-dynamic-modality',
      '--modality-mixing','static','--temporal-upgrade','--route-groups','1','--modality-embedding','none',
      '--fusion-mode','concat','--classifier-head','linear','--static-groups','1','--temporal-sharing','shared','--ffn-sharing','shared',
      '--temporal-mechanism','none','--no-speaker-transition','--no-gated-static-m','--input-dropout','0','--rdrop-alpha','0']
 for k,v in plan['fixed'].items():cmd+=['--'+k.replace('_','-'),str(v)]
 cmd+=['--class-weight','--class-weight-power',str(job['class_weight_power'])] if job['class_weight'] else ['--no-class-weight']
 return cmd


def validate_result(plan,job,result,cfg):
 assert result['state']=='verified' and result['fresh_prediction_replay_exact'] and result['lr_schedule_verified'] and result['class_weight_verified']
 assert result['epochs']==job['epochs'] and result['test_samples']==job['test_utterances']
 model=dict(plan['model_fixed'],dataset=job['dataset'],dropout=job['dropout'],modality_dropout=job['modality_dropout'],synergy_mode=job['synergy_mode'])
 assert cfg['model']==model,'model mismatch'
 assert cfg['effective_synergy_mode']==job['synergy_mode'] and cfg['effective_input_dropout']==0 and cfg['effective_gated_static_m'] is False
 assert cfg['effective_auxiliary_policy']==dict(auxiliary_supervision=False,router_entropy='none',fusion_entropy='none')
 assert cfg['effective_mechanism_policy']==dict(temporal_mechanism='none',speaker_transition=False,av_classifier_weight_decay=None,rdrop_alpha=0.,rdrop_shared_modality_mask=False)
 training=dict(plan['fixed'],**{k:v for k,v in model.items() if k!='missing_threshold'},seed=job['seed'],epochs=job['epochs'],batch_size=32,lr=job['lr'],pickle=job['pickle'],
               selection='test',class_weight=job['class_weight'],class_weight_power=job['class_weight_power'])
 for k,v in training.items():assert cfg['training'].get(k)==v,('training mismatch',k)
 assert cfg['training'].get('normalization_stats') is None and cfg['training'].get('normalization_modalities','')=='' and cfg['normalization'] is None
 assert cfg['training'].get('av_classifier_weight_decay') is None and cfg['parameter_count']==job['reference_parameter_count']+delta_parameters(job)
 assert cfg['pickle_sha256']==job['pickle_sha256'] and cfg['classes']==job['classes'] and cfg['train_class_counts']==job['train_class_counts']
 assert ids_digest(cfg['train_dialogue_ids'])==job['train_ids_sha256'] and ids_digest(cfg['test_dialogue_ids'])==job['test_ids_sha256']
 assert not set(cfg['train_dialogue_ids'])&set(cfg['test_dialogue_ids']) and cfg['selection']=='strict_peak_test_wf1'
 assert all(cfg['training'].get(k) is None for k in ('train_ids','dev_ids','test_ids'))
 if job['class_weight']:
  assert cfg['class_weight_policy']=='train_power_mean_one' and cfg['class_weight_power']==job['class_weight_power']
  raw=[n**(-job['class_weight_power']) for n in job['train_class_counts']];expected=[x/statistics.mean(raw) for x in raw]
  assert all(math.isclose(x,y,rel_tol=2e-6,abs_tol=1e-7) for x,y in zip(cfg['class_weights'],expected))
 else:assert cfg['class_weight_policy']=='none' and cfg['class_weights'] is None


def candidate(dataset,variant,rows,recipe):
 assert len(rows)==3 and {r['seed'] for r in rows}=={0,1,42}
 return dict(dataset=dataset,variant=variant,recipe=recipe,weighted_f1=statistics.mean(r['weighted_f1'] for r in rows),
             accuracy=statistics.mean(r['accuracy'] for r in rows),runs=[dict(seed=r['seed'],id=r['id'],weighted_f1=r['weighted_f1'],accuracy=r['accuracy']) for r in rows])


def result_row(job):
 assert job['state']=='completed'
 return dict(job['result']['selected'],seed=job['seed'],id=job['id'])


def select_bases(plan,jobs,references):
 assert all(j['state']=='completed' for j in jobs if j['stage']<=1)
 selected={};all_candidates={}
 for ds in ('iemocap','meld'):
  refs=[r for r in references if r['dataset']==ds]
  options=[candidate(ds,'F1_linear',refs,dict(plan['base_recipes'][ds]))]
  variants=list(dict.fromkeys(j['variant'] for j in jobs if j['dataset']==ds and j['stage']<=1))
  for variant in variants:
   group=[j for j in jobs if j['dataset']==ds and j['variant']==variant]
   opts={k:group[0][k] for k in ('lr','dropout','modality_dropout')}
   options.append(candidate(ds,variant,[result_row(j) for j in group],opts))
  # max is stable: exact ties preserve the earlier historical/default candidate.
  selected[ds]=max(options,key=lambda r:(r['weighted_f1'],r['accuracy']))
  all_candidates[ds]=options
 return dict(state='selected',criterion=plan['selection_rules']['base'],selected=selected,candidates=all_candidates)


def select_synergy(plan,jobs,bases):
 assert all(j['state']=='completed' for j in jobs if j['stage']==2)
 options=[]
 for name,mode in MODES.items():
  deltas=[];acc=[];by_dataset={}
  for ds in ('iemocap','meld'):
   group=[j for j in jobs if j['stage']==2 and j['variant']==name and j['dataset']==ds]
   c=candidate(ds,name,[result_row(j) for j in group],dict(bases['selected'][ds]['recipe']))
   by_dataset[ds]=c;deltas.append(c['weighted_f1']-bases['selected'][ds]['weighted_f1']);acc.append(c['accuracy']-bases['selected'][ds]['accuracy'])
  options.append(dict(variant=name,mode=mode,mean_delta_wf1=statistics.mean(deltas),mean_delta_acc=statistics.mean(acc),
                      added_parameter_rank=0 if mode=='relay_no_l' else 1,datasets=by_dataset))
 best=max(options,key=lambda c:(c['mean_delta_wf1'],c['mean_delta_acc'],-c['added_parameter_rank']))
 return dict(state='selected',criterion=plan['selection_rules']['S'],selected=best,candidates=options)


def resolve(plan,state,references):
 records=list(state['jobs'].values());changed=False
 if 'base_selection' not in state and all(j['state']=='completed' for j in records if j['stage']<=1):
  state['base_selection']=select_bases(plan,records,references);changed=True
  for j in records:
   if j['stage']>=2:j.update(state['base_selection']['selected'][j['dataset']]['recipe']);j['base_reference']=state['base_selection']['selected'][j['dataset']]['variant']
 if 'base_selection' in state and 'synergy_selection' not in state and all(j['state']=='completed' for j in records if j['stage']==2):
  state['synergy_selection']=select_synergy(plan,records,state['base_selection']);changed=True
  for j in records:
   if j['stage']==3:j['synergy_mode']=state['synergy_selection']['selected']['mode'];j['S_reference']=state['synergy_selection']['selected']['variant']
 return changed


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
 pp=Path(args.plan).resolve();p=json.loads(pp.read_text());root=Path(p['root']);code=Path(p['code_root']);verifier=root/'pipeline/verify_result.py'
 assert p['protocol']=='f1linear_regularization_synergy_power_stages' and p['seeds']==[0,1,42] and p['server']=='biggpu'
 assert {g['index']:g['uuid'] for g in p['gpus']}==HEALTHY and 4 not in HEALTHY
 assert p['rho_values']==[.1,.15] and p['meld_dropout_grid']==[.2,.3,.4] and p['meld_lr_grid']==[.0001,.0002,.0003]
 assert p['fixed']==dict(layers=2,heads=8,ffn_ratio=4,attention_dropout=.1,auxiliary_weight=.3,weight_decay=.0001,threads=1,lr_scheduler='cosine')
 assert p['dim']==256 and p['selection']=='test'
 commit=(root/'source_commit.txt').read_text().strip();reference=Path(p['raw_reference_snapshot'])
 assert hashlib.sha256(reference.read_bytes()).hexdigest()==p['raw_reference_sha256']
 refs=[r for r in json.loads(reference.read_text())['runs'] if r['variant']=='F1_linear'];assert len(refs)==6
 proofpath=Path(p['probe_verification']['path']);assert hashlib.sha256(proofpath.read_bytes()).hexdigest()==p['probe_verification']['sha256']
 proof=json.loads(proofpath.read_text());assert proof['state']=='verified' and proof['source_commit']==commit
 assert {(r['dataset'],r['mode']) for r in proof['runs']}=={(ds,m) for ds in ('iemocap','meld') for m in ('none',*MODES.values())}
 jobs=make_jobs(p);assert len(jobs)==len({j['id'] for j in jobs})==63 and sum(j['epochs'] for j in jobs)==4050
 if (root/'state.json').exists():raise FileExistsError('inspect the existing controller before any resubmission')
 files=[pp,Path(__file__).resolve(),REF,verifier,proofpath,reference,*(code/'dialogue_mixer').glob('*.py')]
 def hashes():return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
 frozen=hashes();state=dict(state='running',source_commit=commit,source_sha256=frozen,plan=p,controller_pid=os.getpid(),started_at=time.time(),jobs={j['id']:j for j in jobs});processes={}
 (root/'runs').mkdir(exist_ok=True);(root/'logs').mkdir(exist_ok=True)
 def save():
  f=root/'.state.tmp';f.write_text(json.dumps(state,indent=2)+'\n');f.replace(root/'state.json')
  for k in ('base_selection','synergy_selection'):
   if k in state:(root/(k+'.json')).write_text(json.dumps(state[k],indent=2)+'\n')
 def launch(command,env,path):
  with path.open('x') as log:return subprocess.Popen(command,cwd=code,env=dict(os.environ,**env),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save();last=0
 try:
  while True:
   assert hashes()==frozen and (root/'source_commit.txt').read_text().strip()==commit,'frozen source changed'
   for name,child in list(processes.items()):
    rc=child.poll()
    if rc is None:continue
    j=state['jobs'][name]
    if j['state']=='running' and rc==0:
     cmd=[p['python'],str(verifier),'--code',str(code),'--run',j['output']];child=launch(cmd,j['environment'],root/'logs'/f'{name}_verify.log')
     j.update(state='verifying',training_returncode=0,training_finished_at=time.time(),verification_pid=child.pid,verification_command=cmd);processes[name]=child;save();continue
    verifying=j['state']=='verifying';j.update(state='failed',finished_at=time.time(),failure='verification failed' if verifying else 'training failed')
    j['verification_returncode' if verifying else 'training_returncode']=rc
    if verifying and rc==0:
     try:
      result=json.loads((Path(j['output'])/'verification.json').read_text());cfg=json.loads((Path(j['output'])/'config.json').read_text());validate_result(p,j,result,cfg);assert cfg['source_commit']==commit
      j.update(state='completed',result=result,parameter_count=cfg['parameter_count']);j.pop('failure')
     except (AssertionError,KeyError,ValueError,OSError) as e:j['failure']=repr(e)
    del processes[name];save()
   if resolve(p,state,refs):save()
   records=list(state['jobs'].values())
   if resource.block_dependent_jobs(records):save()
   if all(j['state'] in TERMINAL for j in records) and not processes:
    state.update(state='completed' if all(j['state']=='completed' for j in records) else 'failed',finished_at=time.time());save();return 0 if state['state']=='completed' else 1
   pending=resource.ready_jobs(records)
   if pending and time.time()-last>=p['launch_stagger_seconds']:
    devices=gpu_status();own={i:{str(proc.pid) for n,proc in processes.items() if state['jobs'][n]['gpu_index']==i} for i in HEALTHY};i=select_gpu(p,devices,own)
    if i is not None:
     j=pending[0];out=root/'runs'/j['id'];assert not out.exists()
     env=dict(CUDA_VISIBLE_DEVICES=HEALTHY[i],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
     cmd=build_command(p,j,out);child=launch(cmd,env,root/'logs'/f"{j['id']}.log");j.update(state='running',pid=child.pid,output=str(out),command=cmd,environment=env,gpu_index=i,gpu_uuid=HEALTHY[i],free_mib_before_launch=devices[i]['free_mib'],started_at=time.time());processes[j['id']]=child;last=time.time();save()
   time.sleep(p['poll_seconds'])
 except BaseException as e:state.update(state='controller_stopped',error=repr(e),controller_stopped_at=time.time());save();raise

if __name__=='__main__':raise SystemExit(main())
