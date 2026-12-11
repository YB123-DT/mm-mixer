"""No retraining: inspect equal MELD scores and the learned SwiGLU magnitude."""
import json,math,sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'code'))
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
torch.set_num_threads(1)
p=json.loads((root/'pipeline/plan.json').read_text());refs=json.loads(Path(p['reference_snapshot']).read_text());state=json.loads((root/'state.json').read_text());assert state['state']=='completed'
comparison=[];details=[]
for j in state['jobs'].values():
 run=Path(j['output']);ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed'])
 pred=json.loads((run/'best_test_predictions.json').read_text());old=json.loads((Path(ref['output'])/'best_test_predictions.json').read_text())
 assert pred['labels']==old['labels']
 comparison.append(dict(id=j['id'],changed_predictions_vs_M4=sum(x!=y for x,y in zip(pred['predictions'],old['predictions'])),samples=len(pred['labels'])))
 if j['dataset']!='meld' or j['variant']!='M_SwiGLU':continue
 c=json.loads((run/'config.json').read_text());model=build_model(MixerConfig(**c['model'])).cuda().eval();ckpt=torch.load(run/'best_test.pt',map_location='cpu');model.load_state_dict(ckpt['model'],strict=True)
 data=CSSDialogueDataset(c['training']['pickle'],'meld','test',dialogue_ids=c['training']['test_ids']);loader=DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues)
 energy=[[0.,0.] for _ in model.blocks];enabled=[True];hooks=[]
 def hook(index):
  def measure(m,args):
   if not enabled[0]:return
   value,a,_=args;x=m.norm(value)*a[...,None];u=m.value(x);allowed=a[...,None]&a[...,None,:]
   linear=(m.mixer.weight.expand(*value.shape[:2],3,3)*allowed)@u
   extra=m.nonlinear(u)*a[...,None]
   energy[index][0]+=linear.double().square().sum().item();energy[index][1]+=extra.double().square().sum().item()
  return measure
 for i,b in enumerate(model.blocks):hooks.append(b.modality.register_forward_pre_hook(hook(i)))
 saved=[b.modality.up.weight.detach().clone() for b in model.blocks];full_preds=[];off_changed=0;max_delta=0.
 with torch.no_grad():
  for raw in loader:
   batch=move_batch(raw,'cuda:0');valid=batch['umask'];full=model(batch)['logits'][valid];full_preds+=full.argmax(-1).cpu().tolist()
   enabled[0]=False
   for b in model.blocks:b.modality.up.weight.zero_()
   off=model(batch)['logits'][valid]
   off_changed+=(full.argmax(-1)!=off.argmax(-1)).sum().item();max_delta=max(max_delta,(full-off).abs().max().item())
   for b,w in zip(model.blocks,saved):b.modality.up.weight.copy_(w)
   enabled[0]=True
 assert full_preds==pred['predictions']
 details.append(dict(id=j['id'],samples=len(full_preds),replayed_predictions_exact=True,nonlinear_to_linear_l2_percent=[100*math.sqrt(e/max(l,1e-30)) for l,e in energy],max_logit_change_when_branch_disabled=max_delta,changed_predictions_when_branch_disabled=off_changed,scope='post-training inference branch intervention, not separately trained ablation'))
 for h in hooks:h.remove()
proof=dict(state='verified',source_commit=p['source_commit'],prediction_comparison=comparison,meld_swiglu=details,gpu_index=2,gpu_uuid='GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4')
(root/'diagnostics/inference_diagnostics.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))
