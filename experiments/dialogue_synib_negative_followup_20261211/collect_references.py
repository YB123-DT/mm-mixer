"""Verify six single-seed references and align them with every M4 seed."""
import base64,csv,hashlib,json,math,subprocess
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def restore_csv(encoded,path):
 path.write_bytes(base64.b64decode(encoded,validate=True))

def load_csv(path):
 with path.open(newline='') as f:return {(r['dialogue_id'],int(r['utterance_index'])):r for r in csv.DictReader(f)}
def main():
 p=json.loads((HERE/'reference_plan.json').read_text());dest=REPO/'results/dialogue_synib_negative_followup_20261211';folder=dest/'references';folder.mkdir(parents=True,exist_ok=True)
 subprocess.run(['scp','-q','biggpu:'+p['root']+'/state.json',str(folder/'final_state.json')],check=True);state=json.loads((folder/'final_state.json').read_text());assert state['state']=='completed' and len(state['jobs'])==6
 # Copy only reports/predictions, never model or optimizer weights.
 script='''import base64,json
from pathlib import Path
root=Path(ROOT);result={}
for name in NAMES:
 d=root/'runs'/name;result[name]={f:json.loads((d/f).read_text()) for f in ['config.json','history.json','best_test_metrics.json','best_test_predictions.json','verification.json','status.json']};result[name]['samples.csv']=base64.b64encode((d/'samples.csv').read_bytes()).decode('ascii')
print(json.dumps(result))
'''.replace('ROOT',repr(p['root'])).replace('NAMES',repr([j['id'] for j in p['jobs']]))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));models={};metrics=[];proofs=[]
 for j in p['jobs']:
  f=payload[j['id']];d=folder/'runs'/j['id'];d.mkdir(parents=True,exist_ok=True)
  for name,obj in f.items():
   if name.endswith('.csv'):restore_csv(obj,d/name)
   else:(d/name).write_text(json.dumps(obj,indent=2)+'\n')
  c=f['config.json'];v=f['verification.json'];h=f['history.json'];b=f['best_test_metrics.json'];pred=f['best_test_predictions.json'];rows=load_csv(d/'samples.csv')
  assert c['reference_source_commit']==p['reference_source_commit'] and c['model']['modality']==j['modality'] and c['causal'] and not c['probe']
  assert c['training']['seed']==0 and c['training']['fresh_random_initialization'] and not c['training']['loaded_pretrained_weights'];assert c['pickle_sha256']==j['pickle_sha256']
  assert len(h)==v['epochs']==j['epochs']==f['status.json']['epochs'] and v['state']=='verified' and v['fresh_prediction_replay_exact']
  assert max(h,key=lambda x:x['weighted_f1'])['epoch']==b['epoch']==v['selected_epoch'];assert len(rows)==c['test_utterances']==j['test_utterances']
  assert hashlib.sha256((d/'samples.csv').read_bytes()).hexdigest()==v['sample_csv_sha256']
  for row in h:
   for key,offset in [('learning_rate',1),('next_learning_rate',0)]:
    expected=j['lr']*(1+math.cos(math.pi*(row['epoch']-offset)/j['epochs']))/2;assert math.isclose(row[key],expected,rel_tol=1e-8,abs_tol=1e-12)
  for key in ['weighted_f1','accuracy','macro_f1','class_f1','confusion_matrix']:assert pred['metrics'][key]==b[key]
  cm=[[0]*len(c['classes']) for _ in c['classes']]
  for row in rows.values():cm[int(row['label'])][int(row['prediction'])]+=1
  assert cm==b['confusion_matrix'];support=[sum(r) for r in cm];n=sum(support);f1=[2*cm[i][i]/max(1,support[i]+sum(r[i] for r in cm)) for i in range(len(cm))]
  assert abs(sum(a*b for a,b in zip(support,f1))/n-b['weighted_f1'])<1e-12
  models[(j['dataset'],j['modality'])]=rows;metrics.append(dict(id=j['id'],dataset=j['dataset'],modality=j['modality'],seed=0,parameter_count=c['parameter_count'],**b));proofs.append(dict(id=j['id'],state='verified',n=n,epochs=j['epochs'],exact_fresh_replay=True,independent_random_training=True))
 comparisons=[];unions=[];stable={};bucket_overlap={};prior_controls={};phase=REPO/'results/dialogue_synib_phase1_20261211/runs'
 for ds in ['iemocap','meld']:
  m4={seed:load_csv(phase/f'{ds}_seed{seed}'/'samples.csv') for seed in [0,1,42]};marg={seed:load_csv(dest/'margins/runs'/f'{ds}_seed{seed}'/'samples.csv') for seed in [0,1,42]};ids=set(m4[0]);assert all(set(m4[seed])==ids for seed in m4)
  single={m:models[(ds,m)] for m in 'tav'};assert all(set(single[m])==ids for m in single)
  good={m:{key for key,r in single[m].items() if int(r['available']) and int(r['label'])==int(r['prediction'])} for m in 'tav'}
  for key in ids:
   assert len({m4[0][key]['label'],*(single[m][key]['label'] for m in 'tav')})==1
   assert all(int(single[m][key]['available'])==int(m4[0][key]['physical_'+m.upper()]) for m in 'tav')
  cfg=json.loads((REPO/'results/dialogue_css_m_axis_controls_20261211/runs'/f'{ds}_M4_seed0'/'config.json').read_text());majority=max(range(len(cfg['train_class_counts'])),key=lambda i:cfg['train_class_counts'][i]);majority_cases={key for key in ids if int(m4[0][key]['label'])==majority}
  prior_controls[ds]=dict(train_majority_class=cfg['classes'][majority],test_majority_n=len(majority_cases),n=len(ids),constant_accuracy=len(majority_cases)/len(ids),constant_weighted_f1=2*(len(majority_cases)/len(ids))**2/(1+len(majority_cases)/len(ids)))
  for seed in [0,1,42]:
   fullgood={key for key,r in m4[seed].items() if int(r['correct_TAV'])};wrong=ids-fullgood
   for m in 'tav':
    lost=good[m]&wrong;rescue=fullgood-good[m];fixed={key for key in wrong if int(m4[seed][key]['correct_'+m.upper()])}
    confident={key for key in lost if float(single[m][key]['margin'])>=.05 and float(marg[seed][key]['margin_TAV'])<=-.05}
    comparisons.append(dict(dataset=ds,reference_seed=0,modality=m,m4_seed=seed,n=len(ids),reference_correct_m4_wrong=len(lost),reference_wrong_m4_correct=len(rescue),both_correct=len(good[m]&fullgood),both_wrong=len(ids-(good[m]|fullgood)),margin05_reference_correct_m4_wrong=len(confident),reference_correct_m4_wrong_nonmajority=len(lost-majority_cases),reference_correct_m4_wrong_labels=dict(Counter(m4[seed][key]['label_name'] for key in lost)),majority_dummy_correct_m4_wrong=len(majority_cases&wrong),fixed_removal_negative=len(fixed),intersection_fixed_and_independent=len(fixed&lost)))
   unions.append(dict(dataset=ds,m4_seed=seed,reference_seed=0,n=len(ids),any_independent_single_correct_m4_wrong=len(set.union(*good.values())&wrong)))
  allwrong=set.intersection(*[{key for key in ids if not int(m4[seed][key]['correct_TAV'])} for seed in [0,1,42]])
  stable[ds]=dict(n=len(ids),m4_wrong_all_three=len(allwrong),independent_single_seed=0,per_modality={m:len(allwrong&good[m]) for m in 'tav'},any_independent_single_correct=len(allwrong&set.union(*good.values())),any_independent_single_correct_nonmajority=len((allwrong&set.union(*good.values()))-majority_cases))
  with (dest/'stable_negative_cases.csv').open(newline='') as f:oldcases=[r for r in csv.DictReader(f) if r['dataset']==ds]
  bucket_overlap[ds]={}
  for name in ['V_added_to_TA','A_added_to_TV','T_added_to_AV','AV_added_to_T']:
   selected={(r['dialogue_id'],int(r['utterance_index'])) for r in oldcases if name in r['stable_buckets'].split('|')}
   bucket_overlap[ds][name]=dict(stable_bucket_n=len(selected),independent_single_correct={m:len(selected&good[m]) for m in 'tav'},any_independent_single_correct=len(selected&set.union(*good.values())),nontext_independent_single_correct=len(selected&(good['a']|good['v'])))
 result=dict(state='verified',formal_training_runs=6,reference_seed=0,metrics=metrics,comparisons=comparisons,any_single_unions=unions,stable_full_errors=stable,original_bucket_overlap=bucket_overlap,class_prior_control=prior_controls,limitations='Independent references trained once with matched budget, not modality-wise optimized or three-seed references; eligible evidence excludes missing chosen input; classifiers differ so pairwise correctness alone is not causal attribution.')
 (dest/'independent_reference_results.json').write_text(json.dumps(result,indent=2)+'\n');(folder/'audit.json').write_text(json.dumps(dict(state='verified',runs=proofs),indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
