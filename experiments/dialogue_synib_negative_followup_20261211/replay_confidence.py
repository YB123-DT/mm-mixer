"""Inference only: recover full probabilities from the six existing references."""
import argparse, hashlib, json, math, os, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);args=p.parse_args()
plan=json.loads(Path(args.plan).read_text());root=Path(plan['root']);outdir=Path(args.output);outdir.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,plan['model_code']);sys.path.insert(0,str(root/'pipeline'))
import torch
from torch.utils.data import DataLoader
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import validate_biggpu_devices
from unimodal import UnimodalCausal
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],inventory)
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a'
torch.set_num_threads(1)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
proof=[]
for job in plan['jobs']:
 d=root/'runs'/job['id'];cfg=json.loads((d/'config.json').read_text());saved=json.loads((d/'best_test_predictions.json').read_text());verify=json.loads((d/'verification.json').read_text());base=json.loads((Path(job['baseline_run'])/'config.json').read_text())
 assert sha(d/'best_test.pt')==verify['checkpoint_sha256']
 assert sha(base['training']['pickle'])==cfg['pickle_sha256']
 for name,digest in base['source_sha256'].items():assert sha(Path(plan['model_code'])/'dialogue_mixer'/name)==digest
 assert sha(root/'pipeline/unimodal.py')==cfg['source_sha256']['unimodal.py']
 model=UnimodalCausal(**cfg['model']).cuda().eval();ckpt=torch.load(d/'best_test.pt',map_location='cpu');model.load_state_dict(ckpt['model'],strict=True)
 data=CSSDialogueDataset(base['training']['pickle'],job['dataset'],'test',dialogue_ids=cfg['test_dialogue_ids']);loader=DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues)
 rows=[];ids=[];ys=[];preds=[];available=[];margins=[]
 with torch.inference_mode():
  for raw in loader:
   batch={k:raw[k].cuda() for k in (job['modality'],'qmask','umask','labels')};valid=batch['umask'];output=model(batch);logits=output['logits'][valid];probs=logits.softmax(-1);labels=batch['labels'][valid];top=probs.topk(2,-1).values
   true=probs.gather(1,labels[:,None]).squeeze(1);others=probs.clone();others.scatter_(1,labels[:,None],-1.);margin=true-others.max(-1).values
   entropy=-(probs*probs.clamp_min(1e-30).log()).sum(-1)/math.log(probs.shape[-1]);metas=[(str(dia),t) for b,dia in enumerate(raw['dialogue_ids']) for t in range(int(raw['umask'][b].sum()))]
   for meta,y,z,a,m,pr,lo,en,t2 in zip(metas,labels.tolist(),logits.argmax(-1).tolist(),output['available'][valid].tolist(),margin.tolist(),probs.tolist(),logits.tolist(),entropy.tolist(),top.tolist()):
    ids.append(list(meta));ys.append(y);preds.append(z);available.append(a);margins.append(m);rows.append(dict(dialogue_id=meta[0],utterance_index=meta[1],label=y,prediction=z,available=bool(a),probabilities=pr,logits=lo,confidence=t2[0],normalized_entropy=en,top1_top2=t2[0]-t2[1]))
 assert ids==saved['ids'] and ys==saved['labels'] and preds==saved['predictions'] and available==saved['available'];assert margins==saved['margins']
 result=dict(job=job['id'],dataset=job['dataset'],modality=job['modality'],seed=0,classes=cfg['classes'],rows=rows)
 path=outdir/(job['id']+'.json');path.write_text(json.dumps(result,indent=2)+'\n');proof.append(dict(job=job['id'],n=len(rows),checkpoint_sha256=verify['checkpoint_sha256'],selected_epoch=ckpt['epoch'],exact_ids_labels_predictions_availability_margins=True,output_sha256=sha(path)));print(job['id'],len(rows),flush=True)
 del model,ckpt;torch.cuda.empty_cache()
(outdir/'audit.json').write_text(json.dumps(dict(state='verified',training=False,server='biggpu',gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,script_sha256=sha(__file__),runs=proof),indent=2)+'\n')
