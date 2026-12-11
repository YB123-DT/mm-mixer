"""Seven whole-dialogue raw-input interventions on one frozen causal M4."""
import argparse,csv,hashlib,json,os,subprocess,sys,time
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);parser.add_argument('--job',required=True);a=parser.parse_args()
p=json.loads(Path(a.plan).read_text());j=next(r for r in p['jobs'] if r['id']==a.job);out=Path(p['root'])/'runs'/j['id'];assert not out.exists();out.mkdir()
sys.path.insert(0,p['model_code'])
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch,validate_biggpu_devices
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase1_analysis_reference import COMBINATIONS,SINGLES,categorize,summarize_samples

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
torch.set_num_threads(1)
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True);validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],inventory)
gpu=next(g for g in p['gpus'] if g['uuid']==os.environ['CUDA_VISIBLE_DEVICES']);assert gpu['index']!=4
run=Path(j['run']);c=json.loads((run/'config.json').read_text());oldv=json.loads((run/'verification.json').read_text())
assert c['model']['causal'] and c['model']['fusion_mode']=='concat' and c['model']['classifier_head']=='linear' and c['model']['m_axis_variant']=='full'
assert c['source_commit']==j['model_source_commit'] and c['parameter_count']==j['parameter_count']
assert c['normalization'] is None and not c['training']['class_weight'] and c['model']['synergy_mode']=='none'
assert oldv['fresh_prediction_replay_exact'] and sha(run/'best_test.pt')==j['checkpoint_sha256']==oldv['checkpoint_sha256']
assert sha(c['training']['pickle'])==c['pickle_sha256']==j['pickle_sha256']
for name,digest in c['source_sha256'].items():assert sha(Path(p['model_code'])/'dialogue_mixer'/name)==digest
checkpoint=torch.load(run/'best_test.pt',map_location='cpu');model=build_model(MixerConfig(**c['model'])).cuda().eval();model.load_state_dict(checkpoint['model'],strict=True);assert sum(v.numel() for v in model.parameters())==j['parameter_count']
def state_sha():
 h=hashlib.sha256()
 for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
initial=state_sha();data=CSSDialogueDataset(c['training']['pickle'],j['dataset'],'test',dialogue_ids=c['test_dialogue_ids']);loader=DataLoader(data,batch_size=c['training']['batch_size'],shuffle=False,collate_fn=collate_dialogues)
all_predictions={k:[] for k in COMBINATIONS};all_eligible={k:[] for k in COMBINATIONS};labels=[];samples=[];started=time.time()
with torch.no_grad():
 for raw in loader:
  batch=move_batch(raw,'cuda:0');valid=batch['umask'];truth=batch['labels'][valid].cpu().tolist();labels+=truth;physical=None;batch_preds={};batch_eligible={};batch_margins={};batch_py={};batch_top={}
  for keep in COMBINATIONS:
   modified={k:v for k,v in batch.items() if k!='physical_available'}
   for m in ('t','a','v'):
    if m.upper() not in keep:modified[m]=torch.zeros_like(batch[m])
   result=model(modified)
   if keep=='TAV':
    physical=result['physical_available'];repeat=model(modified)
    assert torch.equal(result['logits'],repeat['logits'])
   selected=torch.tensor([m in keep for m in SINGLES],device='cuda:0');expected=physical&selected
   assert torch.equal(result['physical_available'],expected) and torch.equal(result['available'],expected)
   assert result['hidden'][~expected].count_nonzero()==0 and result['weights'] is None
   allowed=expected[...,None]&expected[...,None,:]
   assert result['routes'].masked_select(~allowed.unsqueeze(0).expand_as(result['routes'])).count_nonzero()==0
   assert torch.isfinite(result['logits']).all()
   probs=torch.softmax(result['logits'][valid],dim=-1);ys=batch['labels'][valid]
   py=probs.gather(1,ys[:,None]).squeeze(1);competitors=probs.clone();competitors.scatter_(1,ys[:,None],-1.)
   batch_margins[keep]=(py-competitors.max(-1).values).cpu().tolist();batch_py[keep]=py.cpu().tolist();batch_top[keep]=probs.max(-1).values.cpu().tolist()
   pred=result['logits'].argmax(-1)[valid].cpu().tolist();eligible=expected.any(-1)[valid].cpu().tolist()
   all_predictions[keep]+=pred;all_eligible[keep]+=eligible;batch_preds[keep]=pred;batch_eligible[keep]=eligible
  offset=0
  for b,dialogue in enumerate(raw['dialogue_ids']):
   n=int(raw['umask'][b].sum())
   for t in range(n):
    index=offset+t;pred={k:batch_preds[k][index] for k in COMBINATIONS};eligible={k:batch_eligible[k][index] for k in COMBINATIONS};label=truth[index]
    samples.append(dict(dataset=j['dataset'],seed=j['seed'],dialogue_id=dialogue,utterance_index=t,dialogue_length=n,label=label,label_name=c['classes'][label],adjacent_shift=-1 if t==0 else int(truth[index]!=truth[index-1]),physical={m:bool(physical[b,t,i]) for i,m in enumerate(SINGLES)},predictions=pred,eligible=eligible,margins={k:batch_margins[k][index] for k in COMBINATIONS},true_prob={k:batch_py[k][index] for k in COMBINATIONS},top_prob={k:batch_top[k][index] for k in COMBINATIONS},**categorize(pred,label,eligible)))
   offset+=n
  assert offset==len(truth)
assert state_sha()==initial
recorded=json.loads((run/'best_test_predictions.json').read_text());selected_metrics=json.loads((run/'best_test_metrics.json').read_text());assert labels==recorded['labels'] and all_predictions['TAV']==recorded['predictions']
rows=[]
for keep in COMBINATIONS:
 pred=all_predictions[keep];signal=np.asarray(all_eligible[keep],dtype=bool);target=np.asarray(labels);guesses=np.asarray(pred);assert len(pred)==len(samples)==len(labels)
 metrics=dict(inputs=keep,n=len(labels),signal_available_n=int(signal.sum()),no_signal_n=int((~signal).sum()),weighted_f1=float(f1_score(labels,pred,average='weighted',zero_division=0)),accuracy=float(accuracy_score(labels,pred)),macro_f1=float(f1_score(labels,pred,average='macro',labels=list(range(model.config.classes)),zero_division=0)),class_f1=f1_score(labels,pred,labels=list(range(model.config.classes)),average=None,zero_division=0).tolist(),confusion_matrix=confusion_matrix(labels,pred,labels=list(range(model.config.classes))).tolist(),eligible_accuracy=float((target[signal]==guesses[signal]).mean()) if signal.any() else None)
 rows.append(metrics)
 if keep=='TAV':
  for key in ['weighted_f1','accuracy','macro_f1']:assert abs(metrics[key]-selected_metrics[key])<1e-12
  assert metrics['class_f1']==selected_metrics['class_f1']
summary=summarize_samples(samples,c['classes'])
fields=['dataset','seed','dialogue_id','utterance_index','dialogue_length','label','label_name','adjacent_shift',*[f'physical_{m}' for m in SINGLES],*[f'{name}_{k}' for k in COMBINATIONS for name in ['pred','eligible','correct']],*[f'{name}_{k}' for k in COMBINATIONS for name in ['margin','p_y','p_top1']],'category','text_negative']
with (out/'samples.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
 for row in samples:
  flat={k:row[k] for k in fields if k in row};flat['text_negative']=int(row['text_negative']);flat.update({f'physical_{m}':int(row['physical'][m]) for m in SINGLES})
  for k in COMBINATIONS:flat.update({f'pred_{k}':row['predictions'][k],f'eligible_{k}':int(row['eligible'][k]),f'correct_{k}':int(row['correct'][k]),f'margin_{k}':row['margins'][k],f'p_y_{k}':row['true_prob'][k],f'p_top1_{k}':row['top_prob'][k]})
  writer.writerow(flat)
proof=dict(state='verified',id=j['id'],dataset=j['dataset'],seed=j['seed'],classes=c['classes'],checkpoint=str(run/'best_test.pt'),checkpoint_sha256=j['checkpoint_sha256'],selected_epoch=checkpoint['epoch'],model_source_commit=c['source_commit'],analysis_source_commit=p['analysis_source_commit'],pickle_sha256=c['pickle_sha256'],parameter_count=j['parameter_count'],gpu=gpu,original_tav_predictions_exact=True,original_tav_metrics_exact=True,repeat_tav_logits_exact=True,parameters_unchanged=True,state_sha256=initial,sample_csv_sha256=sha(out/'samples.csv'),test_dialogue_ids=c['test_dialogue_ids'],scope=p['intervention_scope'],elapsed_seconds=time.time()-started,metrics=rows,summary=summary)
(out/'result.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(dict(id=j['id'],state='verified',n=summary['n'],categories=summary['categories'],text_negative=summary['text_negative']),ensure_ascii=False))
