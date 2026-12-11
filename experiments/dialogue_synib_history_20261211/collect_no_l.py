"""Collect and verify six independent no-L controls, never transfer weights."""
import base64,csv,hashlib,json,math,subprocess
from pathlib import Path
from analyze_history import comparison
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DEST=ROOT/'results/dialogue_synib_history_20261211';OLD=ROOT/'results/dialogue_synib_negative_followup_20261211'
def main():
 p=json.loads((HERE/'plan.json').read_text());remote=p['root'];dest=DEST/'no_l';dest.mkdir(exist_ok=True)
 for name in ['state.json','probe_verification.json','source_snapshot.json']:
  subprocess.run(['scp','-q','biggpu:'+remote+'/'+name,str(dest/name)],check=True)
 state=json.loads((dest/'state.json').read_text());assert state['state']=='completed' and len(state['jobs'])==6
 script='''import base64,json
from pathlib import Path
root=Path(ROOT);output={}
for name in NAMES:
 d=root/'runs'/name;output[name]={f:json.loads((d/f).read_text()) for f in ['config.json','history.json','best_test_metrics.json','best_test_predictions.json','verification.json','status.json']};output[name]['samples.csv']=base64.b64encode((d/'samples.csv').read_bytes()).decode('ascii')
print(json.dumps(output))
'''.replace('ROOT',repr(remote)).replace('NAMES',repr([j['id'] for j in p['jobs']]))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));metrics=[];models={};proofs=[]
 for j in p['jobs']:
  f=payload[j['id']];d=dest/'runs'/j['id'];d.mkdir(parents=True,exist_ok=True)
  for name,obj in f.items():
   if name.endswith('.csv'):(d/name).write_bytes(base64.b64decode(obj,validate=True))
   else:(d/name).write_text(json.dumps(obj,indent=2)+'\n')
  cfg=f['config.json'];v=f['verification.json'];h=f['history.json'];b=f['best_test_metrics.json'];pred=f['best_test_predictions.json'];baseline=json.loads((OLD/'references/runs'/j['reference_id']/'config.json').read_text())
  assert not cfg['downstream_temporal'] and cfg['model']==baseline['model'] and cfg['training']==baseline['training'];assert cfg['pickle_sha256']==baseline['pickle_sha256']==j['pickle_sha256'];assert cfg['train_dialogue_ids']==baseline['train_dialogue_ids'] and cfg['test_dialogue_ids']==baseline['test_dialogue_ids']
  assert cfg['reference_source_commit']==p['reference_source_commit'] and v['state']=='verified' and v['fresh_prediction_replay_exact'] and not v['probe'];assert len(h)==v['epochs']==j['epochs']==f['status.json']['epochs']
  assert max(h,key=lambda r:r['weighted_f1'])['epoch']==b['epoch']==v['selected_epoch'];assert hashlib.sha256((d/'samples.csv').read_bytes()).hexdigest()==v['sample_csv_sha256']
  assert not any('temporal' in name for name in v['parameter_change_norms'])
  for row in h:
   for key,offset in [('learning_rate',1),('next_learning_rate',0)]:assert math.isclose(row[key],j['lr']*(1+math.cos(math.pi*(row['epoch']-offset)/j['epochs']))/2,rel_tol=1e-8,abs_tol=1e-12)
  rows={(dia,int(t)):dict(dialogue_id=dia,utterance_index=int(t),label=y,prediction=z,available=a) for (dia,t),y,z,a in zip(pred['ids'],pred['labels'],pred['predictions'],pred['available'])};assert len(rows)==j['test_utterances']
  cm=[[0]*len(cfg['classes']) for _ in cfg['classes']]
  for row in rows.values():cm[row['label']][row['prediction']]+=1
  assert cm==b['confusion_matrix'];support=[sum(r) for r in cm];f1=[2*cm[i][i]/max(1,support[i]+sum(r[i] for r in cm)) for i in range(len(cm))];assert abs(sum(a*b for a,b in zip(support,f1))/sum(support)-b['weighted_f1'])<1e-12
  for key in ['weighted_f1','accuracy','macro_f1','class_f1','confusion_matrix']:assert pred['metrics'][key]==b[key]
  models[j['dataset'],j['modality'].upper()]=rows;metrics.append(dict(job=j['id'],dataset=j['dataset'],modality=j['modality'],parameter_count=cfg['parameter_count'],**b));proofs.append(dict(job=j['id'],epochs=v['epochs'],exact_replay=True,source_commit=cfg['reference_source_commit'],checkpoint_sha256=v['checkpoint_sha256']))
 metadata=json.loads((DEST/'intervention/dialogue_metadata.json').read_text());summary=json.loads((DEST/'history_consistency.json').read_text());sample_rows=[]
 with (OLD/'conflict_confidence_cases.csv').open(newline='') as f:previous=list(csv.DictReader(f))
 for group,entry in summary['groups'].items():
  ds,name=group.split('/');selected={(r['dialogue_id'],int(r['utterance_index'])) for r in previous if r['dataset']==ds and r['group']==name};entry['trained_no_L']={};entry['trained_no_L_on_original_decisive_TA']={};full={}
  for m in 'TAV':
   obj=json.loads((OLD/'confidence'/f'{ds}_{m}_seed0.json').read_text());full[m]={(r['dialogue_id'],r['utterance_index']):r for r in obj['rows']};assert set(full[m])==set(models[ds,m]);entry['trained_no_L'][m]=comparison(full[m],models[ds,m],metadata[ds],selected,obj['classes'])
  decisive={k for k in selected if full['T'][k]['available'] and full['A'][k]['available'] and full['T'][k]['prediction']!=full['A'][k]['prediction'] and ((full['T'][k]['prediction']==full['T'][k]['label'])!=(full['A'][k]['prediction']==full['A'][k]['label']))}
  for m in 'TAV':entry['trained_no_L_on_original_decisive_TA'][m]=comparison(full[m],models[ds,m],metadata[ds],decisive,obj['classes'])
  for key in sorted(selected):
   row=dict(dataset=ds,group=name,dialogue_id=key[0],utterance_index=key[1],label=full['T'][key]['label'])
   for m in 'TAV':row[m+'_L']=full[m][key]['prediction'];row[m+'_trained_noL']=models[ds,m][key]['prediction'];row[m+'_available']=full[m][key]['available']
   sample_rows.append(row)
 summary['independent_no_L_training']=dict(state='verified',runs=6,total_formal_epochs=sum(v['epochs'] for v in proofs),seed=0,metrics=metrics,verification=proofs)
 (DEST/'history_consistency.json').write_text(json.dumps(summary,indent=2)+'\n')
 with (DEST/'no_l_comparison_cases.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(sample_rows[0]),lineterminator='\n');w.writeheader();w.writerows(sample_rows)
 (dest/'audit.json').write_text(json.dumps(dict(state='verified',runs=proofs),indent=2)+'\n');print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
