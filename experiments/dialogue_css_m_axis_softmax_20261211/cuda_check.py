"""Actual-feature M5 parameter, RNG, routing and backward checks on CUDA."""
import json,sys
from pathlib import Path
import torch
r=Path(sys.argv[1]);sys.path.insert(0,str(r/'code'))
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
p=json.loads((r/'pipeline/plan.json').read_text());torch.set_num_threads(1);records=[]
for ds in ('iemocap','meld'):
 opts=dict(p['model_fixed'],dataset=ds,**{k:p['recipes'][ds][k] for k in ('dropout','modality_dropout')},synergy_mode='none')
 data=CSSDialogueDataset(p['datasets'][ds]['pickle'],ds,'train');batch=move_batch(collate_dialogues([data[0],data[1]]),'cuda:0')
 for training in (False,True):
  torch.manual_seed(123);base=DialogueMMMixer(MixerConfig(**opts)).cuda().train(training);initcpu=torch.get_rng_state();initgpu=torch.cuda.get_rng_state()
  torch.manual_seed(123);model=DialogueMMMixer(MixerConfig(**opts,m_axis_variant='softmax')).cuda().train(training)
  assert torch.equal(initcpu,torch.get_rng_state()) and torch.equal(initgpu,torch.cuda.get_rng_state())
  assert base.state_dict().keys()==model.state_dict().keys()
  assert all(torch.equal(v,model.state_dict()[k]) for k,v in base.state_dict().items())
  assert sum(x.numel() for x in model.parameters())==p['datasets'][ds]['reference_parameter_count']
  torch.manual_seed(77);ref=base(batch);cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state()
  torch.manual_seed(77);out=model(batch)
  assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
  assert torch.isfinite(out['logits']).all() and (out['routes']>=0).all()
  rows=out['routes'].sum(-1)
  assert torch.all(torch.isclose(rows,torch.ones_like(rows),atol=1e-6)|torch.isclose(rows,torch.zeros_like(rows),atol=1e-6))
  entry=dict(dataset=ds,training=training,same_initial_state=True,parameter_count=p['datasets'][ds]['reference_parameter_count'],CPU_RNG_exact=True,CUDA_RNG_exact=True,row_stochastic_or_masked_zero=True)
  if training:
   loss=torch.nn.functional.cross_entropy(out['logits'][batch['umask']],batch['labels'][batch['umask']]);loss.backward()
   assert all(x.grad is None or torch.isfinite(x.grad).all() for x in model.parameters())
   norms=[b.modality.mixer.weight.grad.norm().item() for b in model.blocks];assert all(n>0 for n in norms)
   entry['route_gradient_norms']=norms
  records.append(entry)
  del base,model,ref,out
proof=dict(state='verified',source_commit=(r/'source_commit.txt').read_text().strip(),records=records,gpu_index=2,gpu_uuid='GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4',torch=torch.__version__)
(r/'diagnostics/cuda_check.json').write_text(json.dumps(proof,indent=2)+'\n');print('four_actual_feature_cuda_checks_verified')
