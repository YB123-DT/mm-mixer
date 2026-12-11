"""Actual-feature CUDA initial weights, mask streams and route constraints."""
import json,sys,types
from pathlib import Path
import torch
r=Path(sys.argv[1]);sys.path.insert(0,str(r/'code'))
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
legacy=types.ModuleType('m_axis_legacy');sys.modules[legacy.__name__]=legacy;legacy.__package__='dialogue_mixer';exec(compile((r/'pipeline/legacy_model.py').read_text(),'legacy_model.py','exec'),legacy.__dict__)
p=json.loads((r/'pipeline/plan.json').read_text());torch.set_num_threads(1);records=[]
for ds in ('iemocap','meld'):
 recipe=p['recipes'][ds];opts=dict(p['model_fixed'],dataset=ds,dropout=recipe['dropout'],modality_dropout=recipe['modality_dropout'],synergy_mode='none')
 data=CSSDialogueDataset(p['datasets'][ds]['pickle'],ds,'train');batch=move_batch(collate_dialogues([data[0],data[1]]),'cuda:0')
 for training in (False,True):
  torch.manual_seed(123);old=legacy.DialogueMMMixer(legacy.MixerConfig(**opts)).cuda().train(training)
  torch.manual_seed(77);ref=old(batch);cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state()
  for mode in ('none','identity','diagonal','off_diagonal','full'):
   torch.manual_seed(123);new=DialogueMMMixer(MixerConfig(**dict(opts,m_axis_variant=mode))).cuda().train(training)
   torch.manual_seed(77);actual=new(batch)
   assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state()),(ds,mode,'RNG')
   route=actual['routes'];diag=route.diagonal(dim1=-2,dim2=-1)
   if mode=='none':assert route.count_nonzero()==0
   if mode=='identity':assert all(len(list(b.modality.mixer.parameters()))==0 for b in new.blocks)
   if mode in ('identity','diagonal'):assert (route*(1-torch.eye(3,device='cuda:0'))).count_nonzero()==0
   if mode=='off_diagonal':assert diag.count_nonzero()==0
   delta=(actual['logits']-ref['logits']).abs().max().item()
   if mode=='full':assert delta==0
   entry=dict(dataset=ds,training=training,mode=mode,CPU_RNG_exact=True,CUDA_RNG_exact=True,max_logit_difference_vs_full=delta)
   if training:
    loss=torch.nn.functional.cross_entropy(actual['logits'][batch['umask']],batch['labels'][batch['umask']]);loss.backward();assert torch.isfinite(loss) and all(x.grad is None or torch.isfinite(x.grad).all() for x in new.parameters())
    if mode in ('diagonal','off_diagonal','full'):
     norms=[b.modality.mixer.weight.grad.norm().item() for b in new.blocks];assert all(v>0 for v in norms);entry['route_gradient_norms']=norms
   records.append(entry);del new,actual
  del old,ref
proof=dict(state='verified',source_commit=(r/'source_commit.txt').read_text().strip(),legacy_source_commit='47fa4ce91e6637684c36c188bbdbecf3d00ae1e3',records=records,gpu_index=2,gpu_uuid='GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',torch=torch.__version__)
(r/'diagnostics/cuda_check.json').write_text(json.dumps(proof,indent=2)+'\n');print('twenty_actual_feature_cuda_checks_verified')
