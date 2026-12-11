"""One fresh independent unimodal causal training, with exact checkpoint replay."""
import argparse,csv,hashlib,json,os,random,subprocess,sys,time
from pathlib import Path
p0=argparse.ArgumentParser();p0.add_argument('--plan',required=True);p0.add_argument('--job',required=True);p0.add_argument('--probe',action='store_true');args=p0.parse_args();p=json.loads(Path(args.plan).read_text());j=next(x for x in p['jobs'] if x['id']==args.job);root=Path(p['root']);dest=root/('probes' if args.probe else 'runs')/j['id'];assert not dest.exists();dest.mkdir(parents=True)
sys.path.insert(0,p['model_code'])
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import validate_biggpu_devices
sys.path.insert(0,str(Path(__file__).resolve().parent))
from centered_audio import CenteredAudio as UnimodalCausal, CenteredDataset as CSSDialogueDataset

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
 return h.hexdigest()
base=json.loads((Path(j['baseline_run'])/'config.json').read_text());assert base['model']['causal'] and base['pickle_sha256']==sha(base['training']['pickle'])
for name,digest in base['source_sha256'].items():assert sha(Path(p['model_code'])/'dialogue_mixer'/name)==digest
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True);validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],inventory)
gpu=next(g for g in p['gpus'] if g['uuid']==os.environ['CUDA_VISIBLE_DEVICES']);assert gpu['index']!=4
random.seed(j['seed']);np.random.seed(j['seed']);torch.manual_seed(j['seed']);torch.cuda.manual_seed_all(j['seed']);torch.set_num_threads(1)
train_ids=base['train_dialogue_ids'][:2] if args.probe else base['train_dialogue_ids'];test_ids=base['test_dialogue_ids'][:2] if args.probe else base['test_dialogue_ids'];epochs=2 if args.probe else j['epochs']
train=CSSDialogueDataset(base['training']['pickle'],j['dataset'],'train',dialogue_ids=train_ids);test=CSSDialogueDataset(base['training']['pickle'],j['dataset'],'test',dialogue_ids=test_ids)
train_loader=DataLoader(train,batch_size=32,shuffle=True,collate_fn=collate_dialogues);test_loader=DataLoader(test,batch_size=32,shuffle=False,collate_fn=collate_dialogues)
model_cfg=dict(dataset=j['dataset'],modality=j['modality'],dim=256,heads=8,layers=2,dropout=j['dropout'],attention_dropout=.1);model=UnimodalCausal(**model_cfg).cuda();initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};opt=torch.optim.AdamW(model.parameters(),lr=j['lr'],weight_decay=1e-4);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=0.)
train_count=sum(len(x['labels']) for x in train);test_count=sum(len(x['labels']) for x in test)
config=dict(preprocessing='offline dialogue x local speaker centering; future-inclusive, label-free; original physical masks retained',centering_counts=dict(train=train.centering_counts,test=test.centering_counts),model=model_cfg,training=dict(seed=j['seed'],epochs=epochs,lr=j['lr'],batch_size=32,weight_decay=1e-4,loss='unweighted CE over all valid utterances including missing chosen inputs',scheduler='cosine',modality_dropout=0.,selection='strict_peak_test_wf1',fresh_random_initialization=True,loaded_pretrained_weights=False),probe=args.probe,causal=True,classes=base['classes'],parameter_count=sum(v.numel() for v in model.parameters()),train_dialogue_ids=train_ids,test_dialogue_ids=test_ids,train_utterances=train_count,test_utterances=test_count,pickle_sha256=base['pickle_sha256'],model_code_source_commit=base['source_commit'],reference_source_commit=p['reference_source_commit'],source_sha256={f.name:sha(f) for f in (root/'pipeline').glob('*.py')},gpu=gpu,environment=dict(torch=torch.__version__,numpy=np.__version__),train_input_available=sum(int((torch.linalg.vector_norm(x[j['modality']].float(),dim=-1)>1e-6).sum()) for x in train))
(dest/'config.json').write_text(json.dumps(config,indent=2)+'\n')
def move(raw):return {k:raw[k].cuda() for k in (j['modality'],'qmask','umask','labels','physical_available')}
@torch.no_grad()
def evaluate(net):
 net.eval();ys=[];pred=[];eligible=[];metas=[];margins=[];probabilities=[]
 for raw in test_loader:
  batch=move(raw);valid=batch['umask'];out=net(batch);logits=out['logits'][valid];labels=batch['labels'][valid];probs=torch.softmax(logits,-1);true=probs.gather(1,labels[:,None]).squeeze(1);others=probs.clone();others.scatter_(1,labels[:,None],-1.)
  probabilities+=probs.cpu().tolist();ys+=labels.cpu().tolist();pred+=logits.argmax(-1).cpu().tolist();eligible+=out['available'][valid].cpu().tolist();margins+=(true-others.max(-1).values).cpu().tolist()
  for b,d in enumerate(raw['dialogue_ids']):metas.extend((str(d),t) for t in range(int(raw['umask'][b].sum())))
 metrics=dict(weighted_f1=float(f1_score(ys,pred,average='weighted',zero_division=0)),accuracy=float(accuracy_score(ys,pred)),macro_f1=float(f1_score(ys,pred,average='macro',labels=list(range(net.config.classes)),zero_division=0)),class_f1=f1_score(ys,pred,labels=list(range(net.config.classes)),average=None,zero_division=0).tolist(),confusion_matrix=confusion_matrix(ys,pred,labels=list(range(net.config.classes))).tolist(),no_input_n=sum(not v for v in eligible),input_available_n=sum(eligible),eligible_accuracy=sum(y==z and e for y,z,e in zip(ys,pred,eligible))/max(1,sum(eligible)))
 return dict(metrics=metrics,labels=ys,predictions=pred,available=eligible,ids=metas,margins=margins,probabilities=probabilities)
best=-1.;history=[];selected=None;first_gradients=None;started=time.time()
for epoch in range(1,epochs+1):
 model.train();total=0.;n=0;lr=opt.param_groups[0]['lr']
 for raw in train_loader:
  batch=move(raw);opt.zero_grad(set_to_none=True);output=model(batch);valid=batch['umask'];loss=torch.nn.functional.cross_entropy(output['logits'][valid],batch['labels'][valid]);assert torch.isfinite(loss);loss.backward()
  assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())
  if first_gradients is None:first_gradients={name:None if v.grad is None else v.grad.norm().item() for name,v in model.named_parameters()}
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();count=int(valid.sum());n+=count;total+=float(loss.detach())*count
 evaluated=evaluate(model);schedule.step();row=dict(epoch=epoch,train_loss=total/n,learning_rate=lr,next_learning_rate=opt.param_groups[0]['lr'],**evaluated['metrics']);history.append(row);(dest/'history.json').write_text(json.dumps(history,indent=2)+'\n')
 if row['weighted_f1']>best:
  best=row['weighted_f1'];selected=dict(epoch=epoch,**evaluated['metrics']);torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=schedule.state_dict(),epoch=epoch,config=config,rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())),dest/'best_test.pt');(dest/'best_test_predictions.json').write_text(json.dumps(evaluated)+'\n');(dest/'best_test_metrics.json').write_text(json.dumps(selected,indent=2)+'\n')
 print(json.dumps(dict(id=j['id'],epoch=epoch,wf1=row['weighted_f1'])),flush=True)
checkpoint=torch.load(dest/'best_test.pt',map_location='cpu');fresh=UnimodalCausal(**model_cfg).cuda().eval();fresh.load_state_dict(checkpoint['model'],strict=True);replay=evaluate(fresh);saved=json.loads((dest/'best_test_predictions.json').read_text());assert replay['labels']==saved['labels'] and replay['predictions']==saved['predictions'] and replay['available']==saved['available']
assert replay['metrics']==saved['metrics'];assert max(history,key=lambda x:x['weighted_f1'])['epoch']==selected['epoch']==checkpoint['epoch']
changes={k:(v.detach().cpu()-initial[k]).norm().item() for k,v in fresh.state_dict().items()};assert changes['classifier.weight']>0 and any(v>0 for k,v in changes.items() if 'qkv' in k)
with (dest/'samples.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['dialogue_id','utterance_index','label','prediction','available','effective_correct','margin'])
 for (dia,t),y,z,e,margin in zip(replay['ids'],replay['labels'],replay['predictions'],replay['available'],replay['margins']):w.writerow([dia,t,y,z,int(e),int(e and y==z),margin])
proof=dict(state='verified',id=j['id'],epochs=epochs,probe=args.probe,selected_epoch=selected['epoch'],fresh_prediction_replay_exact=True,parameter_count=config['parameter_count'],checkpoint_sha256=sha(dest/'best_test.pt'),sample_csv_sha256=sha(dest/'samples.csv'),parameter_change_norms=changes,first_batch_gradient_norms=first_gradients,elapsed_seconds=time.time()-started)
(dest/'verification.json').write_text(json.dumps(proof,indent=2)+'\n');(dest/'status.json').write_text(json.dumps(dict(state='complete',epochs=epochs,best=selected),indent=2)+'\n')
print(json.dumps(proof))
