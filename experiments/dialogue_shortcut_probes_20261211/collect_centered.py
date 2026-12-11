"""Verify centered-audio controls and compare confidence errors with raw audio."""
import base64,hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
from analyze_probes import ece
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DEST=ROOT/'results/dialogue_shortcut_probes_20261211'
def main():
 p=json.loads((HERE/'plan.json').read_text());dest=DEST/'centered';dest.mkdir(exist_ok=True)
 for name in ['state.json','probe_verification.json','source_snapshot.json']:
  subprocess.run(['scp','-q','biggpu:'+p['root']+'/'+name,str(dest/name)],check=True)
 state=json.loads((dest/'state.json').read_text());assert state['state']=='completed' and len(state['jobs'])==2
 script='''import base64,json
from pathlib import Path
root=Path(ROOT);result={}
for name in NAMES:
 d=root/'runs'/name;result[name]={f:json.loads((d/f).read_text()) for f in ['config.json','history.json','best_test_metrics.json','best_test_predictions.json','verification.json','status.json']};result[name]['samples.csv']=base64.b64encode((d/'samples.csv').read_bytes()).decode('ascii')
print(json.dumps(result))
'''.replace('ROOT',repr(p['root'])).replace('NAMES',repr([j['id'] for j in p['jobs']]))
 payload=json.loads(subprocess.check_output(['ssh','biggpu',p['python'],'-'],input=script,text=True));results=[]
 for j in p['jobs']:
  f=payload[j['id']];d=dest/'runs'/j['id'];d.mkdir(parents=True,exist_ok=True)
  for name,obj in f.items():
   if name.endswith('.csv'):(d/name).write_bytes(base64.b64decode(obj,validate=True))
   else:(d/name).write_text(json.dumps(obj,indent=2)+'\n')
  c=f['config.json'];h=f['history.json'];v=f['verification.json'];b=f['best_test_metrics.json'];pred=f['best_test_predictions.json'];baseline=json.loads((ROOT/'results/dialogue_synib_negative_followup_20261211/references/runs'/j['reference_id']/'config.json').read_text());assert c['model']==baseline['model'] and c['training']==baseline['training'];assert c['train_dialogue_ids']==baseline['train_dialogue_ids'] and c['test_dialogue_ids']==baseline['test_dialogue_ids'];assert c['pickle_sha256']==baseline['pickle_sha256']==j['pickle_sha256']
  assert c['reference_source_commit']==p['reference_source_commit'] and v['state']=='verified' and v['fresh_prediction_replay_exact'] and not v['probe'];assert len(h)==v['epochs']==j['epochs']==f['status.json']['epochs'];assert max(h,key=lambda r:r['weighted_f1'])['epoch']==b['epoch']==v['selected_epoch'];assert hashlib.sha256((d/'samples.csv').read_bytes()).hexdigest()==v['sample_csv_sha256']
  for row in h:
   for key,offset in [('learning_rate',1),('next_learning_rate',0)]:assert math.isclose(row[key],j['lr']*(1+math.cos(math.pi*(row['epoch']-offset)/j['epochs']))/2,rel_tol=1e-8,abs_tol=1e-12)
  raw=json.loads((DEST/'frozen'/f"{j['dataset']}_A_test.json").read_text());assert pred['ids']==[[r['dialogue_id'],r['utterance_index']] for r in raw['rows']];assert pred['labels']==[r['label'] for r in raw['rows']];assert all(pred['available']) and b['no_input_n']==0;assert c['parameter_count']==baseline['parameter_count']
  labels=np.array(pred['labels']);original=np.array([r['probabilities'] for r in raw['rows']]);center=np.array(pred['probabilities']);n=len(labels);classes=len(raw['classes']);probs=[original,center];names=['raw','centered'];metrics={};diags=sorted({r['dialogue_id'] for r in raw['rows']});index={v:i for i,v in enumerate(diags)};cms=np.zeros((len(diags),2,classes,classes));hce=np.zeros((len(diags),3))
  for name,pp in zip(names,probs):
   z=pp.argmax(-1);conf=pp.max(-1);wrong=z!=labels;over=wrong&(conf>=.75);metrics[name]=dict(**ece(pp,labels),weighted_f1=0.,errors=int(wrong.sum()),high_confidence_errors=int(over.sum()),high_confidence_error_rate_all=float(over.mean()),high_confidence_error_fraction_errors=float(over.sum()/max(1,wrong.sum())))
  for i,r in enumerate(raw['rows']):
   ix=index[r['dialogue_id']];hce[ix,2]+=1
   for k,pp in enumerate(probs):
    z=int(pp[i].argmax());cms[ix,k,labels[i],z]+=1;hce[ix,k]+=z!=labels[i] and pp[i].max()>=.75
  def wf1(cm):
   support=cm.sum(-1);predicted=cm.sum(-2);diag=cm.diagonal(axis1=-2,axis2=-1);return (support*2*diag/np.maximum(support+predicted,1)).sum(-1)/support.sum(-1)
  scores=wf1(cms.sum(0));metrics['raw']['weighted_f1']=float(scores[0]);metrics['centered']['weighted_f1']=float(scores[1]);assert abs(scores[1]-b['weighted_f1'])<1e-12
  rng=np.random.default_rng(20251211);draw=rng.integers(0,len(diags),size=(5000,len(diags)));bootstrap_cm=cms[draw].sum(1);bf=wf1(bootstrap_cm);counts=hce[draw].sum(1);difference=(counts[:,1]-counts[:,0])/counts[:,2]
  physical=sum(sum(x['speaker_counts'].values()) for x in c['centering_counts']['train']);results.append(dict(dataset=j['dataset'],id=j['id'],seed=0,epoch=b['epoch'],parameter_count=c['parameter_count'],metrics=metrics,wf1_delta_centered_minus_raw=float(scores[1]-scores[0]),wf1_delta_dialogue_bootstrap95=np.quantile(bf[:,1]-bf[:,0],[.025,.975]).tolist(),hce_rate_delta_centered_minus_raw=metrics['centered']['high_confidence_error_rate_all']-metrics['raw']['high_confidence_error_rate_all'],hce_delta_dialogue_bootstrap95=np.quantile(difference,[.025,.975]).tolist(),singleton_groups=dict(train=sum(x['singleton_groups'] for x in c['centering_counts']['train']),test=sum(x['singleton_groups'] for x in c['centering_counts']['test'])),physical_audio_train_n=physical,config_train_input_available_means_centered_nonzero_not_physical=c['train_input_available'],exact_fresh_replay=True,checkpoint_sha256=v['checkpoint_sha256'],epochs=v['epochs']))
 output=dict(state='verified',formal_training_runs=2,formal_epochs=sum(r['epochs'] for r in results),preprocessing='offline per-dialogue per-speaker centering; uses future features and target itself; no labels; singleton physical mask retained',results=results);(DEST/'centered_audio_results.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
