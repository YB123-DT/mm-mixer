"""Actual-feature CUDA S initialization, gradients and private-track checks."""
import json,sys,dataclasses
from pathlib import Path
import torch
r=Path(sys.argv[1]);sys.path.insert(0,str(r/'code'))
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
p=json.loads((r/'pipeline/plan.json').read_text());torch.set_num_threads(1);rows=[]
for ds in ('iemocap','meld'):
 cfg=MixerConfig(**dict(p['model_fixed'],dataset=ds,dropout=.5,modality_dropout=0.,synergy_mode='none'))
 data=CSSDialogueDataset(p['datasets'][ds]['pickle'],ds,'train');batch=move_batch(collate_dialogues([data[0],data[1]]),'cuda:0')
 for mode in ('relay_no_l','relay_l'):
  for training in (False,True):
   torch.manual_seed(123);old=build_model(cfg).cuda();initial=torch.get_rng_state()
   torch.manual_seed(123);new=build_model(dataclasses.replace(cfg,synergy_mode=mode)).cuda();assert torch.equal(initial,torch.get_rng_state())
   old.train(training);new.train(training)
   torch.manual_seed(77);a=old(batch);cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state()
   torch.manual_seed(77);b=new(batch)
   difference=(a['logits']-b['logits']).abs().max().item()
   assert difference==0 and torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state()),(ds,mode,training,difference)
   row=dict(dataset=ds,mode=mode,training=training,max_initial_logit_difference=difference,CPU_RNG_exact=True,CUDA_RNG_exact=True)
   if training:
    loss=torch.nn.functional.cross_entropy(b['logits'][batch['umask']],batch['labels'][batch['umask']]);loss.backward()
    assert all(param.grad is None or torch.isfinite(param.grad).all() for param in new.parameters())
    grad=new.classifier.weight.grad[:,3*cfg.dim:].norm().item();assert grad>0
    row['S_readout_gradient_norm']=grad
    optimizer=torch.optim.AdamW(new.parameters(),lr=p['datasets'][ds]['lr'],weight_decay=1e-4);optimizer.step();optimizer.zero_grad(set_to_none=True)
    c=new(batch);torch.nn.functional.cross_entropy(c['logits'][batch['umask']],batch['labels'][batch['umask']]).backward()
    gate_grad=sum(block.modality.tav_to_s.grad.abs().sum().item() for block in new.blocks);assert gate_grad>0
    row['S_write_gradient_after_step']=gate_grad
   rows.append(row);del old,new,a,b
 private=build_model(dataclasses.replace(cfg,synergy_mode='private_l')).cuda().eval()
 with torch.no_grad():
  a=private(batch);changed={k:(v.clone() if torch.is_tensor(v) else v) for k,v in batch.items()};changed['a']=changed['a']*1.5+torch.randn_like(changed['a'])*.1
  b=private(changed);diff=(a['hidden'][:,:,0]-b['hidden'][:,:,0]).abs().max().item();assert diff==0
 rows.append(dict(dataset=ds,mode='private_l',private_text_hidden_delta_on_audio_perturbation=diff));del private
result=dict(state='verified',source_commit=(r/'source_commit.txt').read_text().strip(),records=rows,gpu_index=2,gpu_uuid='GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',torch=torch.__version__)
(r/'diagnostics/cuda_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
