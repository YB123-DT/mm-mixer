"""Real-feature CUDA initialization, gradient and gate-update checks."""
import dataclasses,json,sys
from pathlib import Path
import torch
r=Path(sys.argv[1]);sys.path.insert(0,str(r/'code'))
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
p=json.loads((r/'pipeline/plan.json').read_text());torch.set_num_threads(1);rows=[]
for ds in ['iemocap','meld']:
 cfg=MixerConfig(ds,dim=256,heads=8,layers=2,dropout=.5,attention_dropout=.1,modality_dropout=.1,temporal_upgrade=True,auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',modality_mixing='static',dynamic_modality=False,fusion_mode='concat',classifier_head='linear',auxiliary_context='projection')
 data=CSSDialogueDataset(p['datasets'][ds]['pickle'],ds,'train');batch=move_batch(collate_dialogues([data[0],data[1]]),'cuda:0')
 for training in [False,True]:
  torch.manual_seed(123);base=DialogueMMMixer(cfg).cuda();init_rng=torch.get_rng_state()
  torch.manual_seed(123);test=DialogueMMMixer(dataclasses.replace(cfg,gated_static_m=True)).cuda()
  assert torch.equal(init_rng,torch.get_rng_state())
  for k,v in base.state_dict().items():assert torch.equal(v,test.state_dict()[k]),k
  base.train(training);test.train(training)
  torch.manual_seed(77);old=base(batch);rng=torch.cuda.get_rng_state()
  torch.manual_seed(77);new=test(batch)
  delta=(old['logits']-new['logits']).abs().max().item()
  assert delta==0 and torch.equal(rng,torch.cuda.get_rng_state())
  gate_updates=[]
  if training:
   valid=batch['umask'];loss=torch.nn.functional.cross_entropy(new['logits'][valid],batch['labels'][valid]);loss.backward()
   optimizer=torch.optim.AdamW(test.parameters(),lr=p['datasets'][ds]['lr'],weight_decay=1e-4)
   for b in test.blocks:
    grad=b.modality.gate_weight.grad;assert torch.isfinite(grad).all() and grad.abs().sum()>0
    gate_updates.append({'gradient_norm':grad.norm().item()})
   optimizer.step()
   for i,b in enumerate(test.blocks):
    assert torch.isfinite(b.modality.gate_weight).all() and b.modality.gate_weight.norm()>0
    gate_updates[i]['weight_norm_after_step']=b.modality.gate_weight.norm().item()
  rows.append(dict(dataset=ds,training=training,max_logit_difference=delta,cuda_rng_exact=True,shared_initial_weights_exact=True,gate_updates=gate_updates))
  del base,test,old,new
result=dict(state='verified',records=rows,source_commit=(r/'source_commit.txt').read_text().strip(),gpu_index=2,gpu_uuid='GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',torch=torch.__version__)
(r/'diagnostics/gpu_zero_init.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
