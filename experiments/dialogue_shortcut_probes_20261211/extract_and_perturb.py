"""Frozen inference exports, exact replay and paired normalized-noise probes."""
import argparse,hashlib,json,math,os,pickle,subprocess,sys,time
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args();plan=json.loads(Path(args.plan).read_text());root=Path(plan['root']);dest=root/'frozen';dest.mkdir(exist_ok=False)
sys.path.insert(0,plan['model_code']);sys.path.insert(0,str(root/'pipeline'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.train import validate_biggpu_devices
from unimodal import UnimodalCausal
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True);validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],inventory);assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e';torch.set_num_threads(1)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def dump(path,obj):path.write_text(json.dumps(obj,separators=(',',':'),ensure_ascii=False)+'\n')
proofs=[];metadata={};start=time.time()
for ds in ['iemocap','meld']:
 job=next(j for j in plan['jobs'] if j['dataset']==ds);base=json.loads((Path(job['baseline_run'])/'config.json').read_text());assert sha(base['training']['pickle'])==base['pickle_sha256']
 for name,digest in base['source_sha256'].items():assert sha(Path(plan['model_code'])/'dialogue_mixer'/name)==digest
 objects=pickle.load(open(base['training']['pickle'],'rb'),encoding='latin1')
 metadata[ds]={str(d):dict(utterances=list(map(str,objects[9][d])),utterance_ids=list(map(str,objects[0][d])),labels=list(map(int,objects[2][d]))) for d in base['train_dialogue_ids']+base['test_dialogue_ids']}
 datasets={split:CSSDialogueDataset(base['training']['pickle'],ds,split,dialogue_ids=base[split+'_dialogue_ids']) for split in ['train','test']}
 train_raw={m:torch.cat([x[m][torch.linalg.vector_norm(x[m],dim=-1)>1e-6] for x in datasets['train']]) for m in 'ta'}
 std={m:train_raw[m].double().std(0,unbiased=False).float() for m in 'ta'}
 for m in std:std[m][std[m]<1e-12]=0
 for model_name in ['T','A','M4']:
  run=Path(job['baseline_run']) if model_name=='M4' else Path(plan['reference_root'])/'runs'/f'{ds}_{model_name}_seed0';cfg=json.loads((run/'config.json').read_text());v=json.loads((run/'verification.json').read_text());assert sha(run/'best_test.pt')==v['checkpoint_sha256'];ckpt=torch.load(run/'best_test.pt',map_location='cpu')
  model=build_model(MixerConfig(**cfg['model'])).cuda().eval() if model_name=='M4' else UnimodalCausal(**cfg['model']).cuda().eval();model.load_state_dict(ckpt['model'],strict=True);assert cfg['train_dialogue_ids']==base['train_dialogue_ids'] and cfg['test_dialogue_ids']==base['test_dialogue_ids']
  for split,data in datasets.items():
   rows=[];hidden=[];projection=[];raw_audio=[];noise_rows=[];full_labels=[];full_pred=[];full_ids=[]
   for bi,raw in enumerate(DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues)):
    keys=('t','a','v','qmask','umask','labels') if model_name=='M4' else (model_name.lower(),'qmask','umask','labels');batch={k:raw[k].cuda() for k in keys};valid=batch['umask'];metas=[(str(d),i) for b,d in enumerate(raw['dialogue_ids']) for i in range(int(raw['umask'][b].sum()))]
    with torch.inference_mode():
     out=model(batch);logits=out['logits'][valid];probs=logits.softmax(-1);ys=batch['labels'][valid];pred=probs.argmax(-1);av=out['physical_available'].any(-1)[valid] if model_name=='M4' else out['available'][valid]
     speakers=raw['qmask'].argmax(-1)[valid.cpu()].tolist()
     for key,y,z,a,l,pv,sp in zip(metas,ys.tolist(),pred.tolist(),av.tolist(),logits.tolist(),probs.tolist(),speakers):rows.append(dict(dialogue_id=key[0],utterance_index=key[1],label=y,prediction=z,available=bool(a),speaker_slot=sp,logits=l,probabilities=pv))
     full_labels+=ys.tolist();full_pred+=pred.tolist();full_ids+=list(map(list,metas))
     if model_name=='A':
      hidden.append(out['hidden'][valid].cpu().numpy());projection.append(model.projection(batch['a'])[valid].cpu().numpy());raw_audio.append(batch['a'][valid].cpu().numpy())
     if split=='test' and model_name in ['T','A']:
      m=model_name.lower();clean_conf=probs.max(-1).values;clean_pred=pred;clean_py=probs.gather(1,ys[:,None]).squeeze(1);scale=std[m].cuda();shape=batch[m].shape;eligible=out['available'];group_correct=(clean_pred==ys);perturb={s:dict(flips=torch.zeros_like(clean_conf),topdrop=torch.zeros_like(clean_conf),truedrop=torch.zeros_like(clean_conf)) for s in [.05,.1,.2]}
      for rep in range(10):
       generator=torch.Generator(device='cuda');generator.manual_seed(20251211+rep*10000+bi);eps=torch.randn(shape,device='cuda',generator=generator)*scale;eps=eps*eligible.unsqueeze(-1)
       for sigma in perturb:
        modified=dict(batch);modified[m]=batch[m]+sigma*eps;changed=model(modified);assert torch.equal(changed['available'],out['available']);npv=changed['logits'][valid].softmax(-1);cp=npv.gather(1,clean_pred[:,None]).squeeze(1);py=npv.gather(1,ys[:,None]).squeeze(1);r=perturb[sigma];r['flips']+=(npv.argmax(-1)!=clean_pred).float();r['topdrop']+=clean_conf-cp;r['truedrop']+=clean_py-py
      for sigma,values in perturb.items():
       for key,y,z,c,a,flip,drop,td in zip(metas,ys.tolist(),pred.tolist(),clean_conf.tolist(),av.tolist(),(values['flips']/10).tolist(),(values['topdrop']/10).tolist(),(values['truedrop']/10).tolist()):noise_rows.append(dict(dialogue_id=key[0],utterance_index=key[1],label=y,prediction=z,available=bool(a),confidence=c,correct=y==z,sigma=sigma,flip_rate=flip,original_top_probability_drop=drop,true_probability_drop=td))
   if split=='test':
    saved=json.loads((run/'best_test_predictions.json').read_text());assert full_labels==saved['labels'] and full_pred==saved['predictions']
    if model_name!='M4':assert full_ids==saved['ids']
   name=f'{ds}_{model_name}_{split}';path=dest/(name+'.json');dump(path,dict(dataset=ds,model=model_name,split=split,classes=base['classes'],rows=rows));proofs.append(dict(name=name,n=len(rows),checkpoint_sha256=v['checkpoint_sha256'],pickle_sha256=base['pickle_sha256'],output_sha256=sha(path),exact_original_test_labels_predictions=split=='test',seen_during_training=split=='train'))
   if model_name=='A':
    np.savez_compressed(dest/(name+'_features.npz'),hidden=np.concatenate(hidden),projection=np.concatenate(projection),raw=np.concatenate(raw_audio),labels=np.array(full_labels),speaker_slot=np.array([r['speaker_slot'] for r in rows]),dialogue_ids=np.array([r['dialogue_id'] for r in rows]),positions=np.array([r['utterance_index'] for r in rows]))
   if noise_rows:dump(dest/(name+'_noise.json'),dict(dataset=ds,model=model_name,replicates=10,noise='sigma * train-only per-feature std; missing mask held fixed; whole dialogue',std_sha256=hashlib.sha256(std[model_name.lower()].numpy().tobytes()).hexdigest(),rows=noise_rows))
  del model,ckpt;torch.cuda.empty_cache();print(ds,model_name,'verified',flush=True)
 dump(dest/(ds+'_train_audio_std.json'),std['a'].tolist())
dump(dest/'metadata.json',metadata);dump(dest/'audit.json',dict(state='verified',training=False,server='biggpu',gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,script_sha256=sha(__file__),runs=proofs,elapsed_seconds=time.time()-start));print('DONE',flush=True)
