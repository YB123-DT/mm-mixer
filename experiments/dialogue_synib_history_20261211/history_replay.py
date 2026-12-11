"""Read exact speaker histories and bypass L in six frozen reference checkpoints."""
import argparse,hashlib,json,math,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args();plan=json.loads(Path(args.plan).read_text());root=Path(plan['root']);ref=Path(plan['reference_root']);dest=root/'intervention';dest.mkdir(exist_ok=False)
sys.path.insert(0,plan['model_code']);sys.path.insert(0,str(root/'pipeline'))
import torch
from torch.utils.data import DataLoader
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import validate_biggpu_devices
from unimodal import UnimodalCausal
from no_l import PointwiseBlock
validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True));assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e'
torch.set_num_threads(1)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
@torch.no_grad()
def bypass(model,batch):
 valid=batch['umask'].bool();raw=torch.where(valid.unsqueeze(-1),batch[model.modality],torch.zeros_like(batch[model.modality]));present=(torch.linalg.vector_norm(raw.float(),dim=-1)>model.config.missing_threshold)&valid
 h=(model.projection(raw)*present.unsqueeze(-1)).unsqueeze(2)
 for b in model.blocks:h=PointwiseBlock.forward(b,h,present.unsqueeze(-1),batch['qmask'])
 return dict(logits=model.classifier(h.squeeze(2)),available=present)
proofs=[];metadata={}
for job in plan['jobs']:
 old=ref/'runs'/job['reference_id'];cfg=json.loads((old/'config.json').read_text());base=json.loads((Path(job['baseline_run'])/'config.json').read_text());saved=json.loads((old/'best_test_predictions.json').read_text());verification=json.loads((old/'verification.json').read_text())
 assert sha(old/'best_test.pt')==verification['checkpoint_sha256'];assert sha(base['training']['pickle'])==cfg['pickle_sha256']
 for name,digest in base['source_sha256'].items():assert sha(Path(plan['model_code'])/'dialogue_mixer'/name)==digest
 assert sha(root/'pipeline/unimodal.py')==cfg['source_sha256']['unimodal.py']
 data=CSSDialogueDataset(base['training']['pickle'],job['dataset'],'test',dialogue_ids=cfg['test_dialogue_ids'])
 meta={str(x['dialogue_id']):dict(labels=x['labels'].tolist(),speakers=x['qmask'].argmax(-1).tolist()) for x in data}
 if job['dataset'] in metadata:assert metadata[job['dataset']]==meta
 metadata[job['dataset']]=meta
 model=UnimodalCausal(**cfg['model']).cuda().eval();ckpt=torch.load(old/'best_test.pt',map_location='cpu');model.load_state_dict(ckpt['model'],strict=True);loader=DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues)
 ids=[];ys=[];preds=[];available=[];margins=[];rows=[]
 with torch.inference_mode():
  for raw in loader:
   batch={k:raw[k].cuda() for k in (job['modality'],'qmask','umask','labels')};valid=batch['umask'];full=model(batch);fullp=full['logits'][valid].softmax(-1);labels=batch['labels'][valid];true=fullp.gather(1,labels[:,None]).squeeze(1);other=fullp.clone();other.scatter_(1,labels[:,None],-1.);margin=true-other.max(-1).values
   metas=[(str(d),t) for b,d in enumerate(raw['dialogue_ids']) for t in range(int(raw['umask'][b].sum()))];ids.extend(map(list,metas));ys+=labels.tolist();preds+=full['logits'][valid].argmax(-1).tolist();available+=full['available'][valid].tolist();margins+=margin.tolist()
   skipped=bypass(model,batch);assert torch.equal(full['available'],skipped['available']);probs=skipped['logits'][valid].softmax(-1)
   for key,y,z,a,pr in zip(metas,labels.tolist(),probs.argmax(-1).tolist(),skipped['available'][valid].tolist(),probs.tolist()):rows.append(dict(dialogue_id=key[0],utterance_index=key[1],label=y,prediction=z,available=bool(a),probabilities=pr))
 assert ids==saved['ids'] and ys==saved['labels'] and preds==saved['predictions'] and available==saved['available'] and margins==saved['margins']
 out=dest/(job['reference_id']+'.json');out.write_text(json.dumps(dict(dataset=job['dataset'],modality=job['modality'],seed=0,rows=rows),separators=(',',':'))+'\n');proofs.append(dict(job=job['reference_id'],n=len(rows),checkpoint_sha256=verification['checkpoint_sha256'],full_replay_exact=True,skipped_L=True,output_sha256=sha(out)));print(job['reference_id'],len(rows),flush=True)
 del model,ckpt;torch.cuda.empty_cache()
meta=dest/'dialogue_metadata.json';meta.write_text(json.dumps(metadata,indent=2)+'\n');(dest/'audit.json').write_text(json.dumps(dict(state='verified',training=False,server='biggpu',gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],script_sha256=sha(__file__),metadata_sha256=sha(meta),runs=proofs),indent=2)+'\n')
