"""Actual-feature CUDA checks for raw input dropout and physical masks."""
import json,sys,dataclasses
from pathlib import Path
import torch
r=Path(sys.argv[1]);sys.path.insert(0,str(r/'code'))
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
p=json.loads((r/'pipeline/plan.json').read_text());torch.set_num_threads(1);records=[]
for ds in ['iemocap','meld']:
 cfg=MixerConfig(ds,dim=256,heads=8,layers=2,dropout=.5,attention_dropout=.1,modality_dropout=.1,temporal_upgrade=True,auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',modality_mixing='static',dynamic_modality=False,fusion_mode='concat',classifier_head='linear',auxiliary_context='projection')
 data=CSSDialogueDataset(p['datasets'][ds]['pickle'],ds,'train');batch=move_batch(collate_dialogues([data[0],data[1]]),'cuda:0')
 torch.manual_seed(123);base=DialogueMMMixer(cfg).cuda();rng=torch.get_rng_state()
 torch.manual_seed(123);new=DialogueMMMixer(dataclasses.replace(cfg,input_dropout=.2)).cuda();assert torch.equal(rng,torch.get_rng_state())
 for key,v in base.state_dict().items():assert torch.equal(v,new.state_dict()[key])
 base.eval();new.eval()
 with torch.no_grad():
  old=base(batch);out=new(batch)
 assert torch.equal(old['logits'],out['logits'])
 records.append(dict(dataset=ds,mode='eval',outputs_exact=True,shared_initial_weights_exact=True))
 base.train();new.train()
 torch.manual_seed(19);old=base(batch)
 torch.manual_seed(19);out=new(batch)
 assert torch.equal(old['physical_available'],out['physical_available'])
 assert torch.equal(old['dropped_available'],out['dropped_available'])
 assert not torch.equal(old['logits'],out['logits'])
 valid=batch['umask'];loss=torch.nn.functional.cross_entropy(out['logits'][valid],batch['labels'][valid]);loss.backward()
 assert torch.isfinite(loss)
 grads=[p.grad for p in new.parameters() if p.grad is not None];assert grads and all(torch.isfinite(g).all() for g in grads)
 norm=new.projections['t'][1].weight.grad.norm().item();assert norm>0
 records.append(dict(dataset=ds,mode='train',physical_mask_exact=True,modality_dropout_mask_exact=True,augmented_outputs_differ=True,finite_nonzero_gradient_norm=norm))
 del base,new,old,out
result=dict(state='verified',records=records,source_commit=(r/'source_commit.txt').read_text().strip(),gpu_index=2,gpu_uuid='GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',torch=torch.__version__)
(r/'diagnostics/input_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
