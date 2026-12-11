"""Compare learned branch magnitudes at LR multipliers 1 and 10, no training."""
import json,math,sys,os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'code'))
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
torch.set_num_threads(1);p=json.loads((root/'pipeline/plan.json').read_text());refs=json.loads(Path(p['nonlinear_reference_snapshot']).read_text());state=json.loads((root/'state.json').read_text());assert state['state']=='completed'
records=[];loaders={}
for j in state['jobs'].values():
 ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed'] and r['variant']==j['variant']);entry=dict(id=j['id'],dataset=j['dataset'],variant=j['variant'],seed=j['seed'])
 oldpred=json.loads((Path(ref['output'])/'best_test_predictions.json').read_text());newpred=json.loads((Path(j['output'])/'best_test_predictions.json').read_text());assert oldpred['labels']==newpred['labels']
 entry['changed_predictions_up10_vs_up1']=sum(x!=y for x,y in zip(oldpred['predictions'],newpred['predictions']))
 for setting,run in [('up1',Path(ref['output'])),('up10',Path(j['output']))]:
  c=json.loads((run/'config.json').read_text());model=build_model(MixerConfig(**c['model'])).cuda().eval();model.load_state_dict(torch.load(run/'best_test.pt',map_location='cpu')['model'],strict=True)
  key=j['dataset']
  if key not in loaders:
   data=CSSDialogueDataset(c['training']['pickle'],key,'test',dialogue_ids=c['training']['test_ids']);loaders[key]=DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues)
  energy=[[0.,0.] for _ in model.blocks];enabled=[True];hooks=[]
  def hook(index):
   def measure(m,args):
    if not enabled[0]:return
    value,a,_=args;x=m.norm(value)*a[...,None];u=m.value(x);allowed=a[...,None]&a[...,None,:]
    linear=(m.mixer.weight.expand(*value.shape[:2],3,3)*allowed)@u;extra=m.nonlinear(u)*a[...,None]
    energy[index][0]+=linear.double().square().sum().item();energy[index][1]+=extra.double().square().sum().item()
   return measure
  for i,b in enumerate(model.blocks):hooks.append(b.modality.register_forward_pre_hook(hook(i)))
  saved=[b.modality.up.weight.detach().clone() for b in model.blocks];full_preds=[];changed=0;max_delta=0.
  with torch.no_grad():
   for raw in loaders[key]:
    batch=move_batch(raw,'cuda:0');valid=batch['umask'];full=model(batch)['logits'][valid];full_preds+=full.argmax(-1).cpu().tolist();enabled[0]=False
    for b in model.blocks:b.modality.up.weight.zero_()
    off=model(batch)['logits'][valid];changed+=(full.argmax(-1)!=off.argmax(-1)).sum().item();max_delta=max(max_delta,(full-off).abs().max().item())
    for b,w in zip(model.blocks,saved):b.modality.up.weight.copy_(w)
    enabled[0]=True
  expected=json.loads((run/'best_test_predictions.json').read_text())['predictions'];assert full_preds==expected
  entry[setting]=dict(epoch=json.loads((run/'best_test_metrics.json').read_text())['epoch'],replayed_predictions_exact=True,nonlinear_to_linear_l2_percent=[100*math.sqrt(e/max(l,1e-30)) for l,e in energy],changed_predictions_when_branch_disabled=changed,max_logit_change_when_branch_disabled=max_delta)
  for h in hooks:h.remove()
  del model
 records.append(entry)
proof=dict(state='verified',source_commit=p['source_commit'],records=records,scope='descriptive best-checkpoint output norms and post-training inference interventions; not separately trained removal ablations',gpu_index=next(g['index'] for g in p['gpus'] if g['uuid']==os.environ['CUDA_VISIBLE_DEVICES']),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
(root/'diagnostics/inference_diagnostics.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))
