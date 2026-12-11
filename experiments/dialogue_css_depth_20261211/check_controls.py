"""Actual depth traces, capacity, gradients/FLOPs and twelve depth2 replays."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);a=p.parse_args();plan=json.loads(Path(a.plan).read_text());root=Path(plan['root']);sys.path.insert(0,plan['code_root'])
import torch
from torch.utils.data import DataLoader
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import evaluate,validate_biggpu_devices
validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True));torch.set_num_threads(1)
rows=[];replays=[]
for ds in ['iemocap','meld']:
 base=Path(plan['baseline_root'])/'runs'/f'{ds}_M4_seed0';cfg=json.loads((base/'config.json').read_text());data=CSSDialogueDataset(cfg['training']['pickle'],ds,'test',dialogue_ids=cfg['test_dialogue_ids']);batch=collate_dialogues([data[0],data[1]]);previous_count=None;previous_flops=None
 for depth in [2,3,4]:
  state=None;rng=None;counts=[];flops=[]
  for order in ['O0','O2']:
   torch.manual_seed(123);model=build_model(MixerConfig(**dict(cfg['model'],layers=depth,block_order=order))).eval();count=sum(p.numel() for p in model.parameters());counts.append(count)
   if state is None:state={k:v.clone() for k,v in model.state_dict().items()};rng=torch.get_rng_state()
   else:assert torch.equal(rng,torch.get_rng_state()) and all(torch.equal(model.state_dict()[k],v) for k,v in state.items())
   calls=[];handles=[]
   for b in model.blocks:
    for name,part in [('L',b.temporal),('M',b.modality),('D',b.ffn)]:handles.append(part.register_forward_pre_hook(lambda module,args,name=name:calls.append(name)))
   with torch.inference_mode(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:output=model(batch)
   for h in handles:h.remove()
   expected='MLD'*depth if order=='O2' else ''.join('LMD' if i%2==0 else 'MLD' for i in range(depth));assert ''.join(calls)==expected;f=sum(x.flops for x in prof.key_averages());flops.append(f);assert output['hidden'][~output['physical_available']].count_nonzero()==0
   model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4);valid=batch['umask'];before={name:p.detach().clone() for name,p in model.named_parameters() if any(name.startswith(f'blocks.{i}.') for i in range(2,depth))};loss=torch.nn.functional.cross_entropy(model(batch)['logits'][valid],batch['labels'][valid]);loss.backward();updates={}
   for name,p in model.named_parameters():
    if name in before:assert p.grad is not None and torch.isfinite(p.grad).all()
   opt.step()
   for i in range(2,depth):
    for suffix in ['temporal.qkv.weight','modality.mixer.weight','ffn.0.weight']:
     name=f'blocks.{i}.'+suffix;change=(dict(model.named_parameters())[name].detach()-before[name]).norm().item();assert change>0;updates[name]=change
   rows.append(dict(dataset=ds,order=order,layers=depth,trace=''.join(calls),parameters=count,matrix_flops_profiled_batch=f,valid_utterances=int(valid.sum()),batch_shape=list(valid.shape),same_depth_initialization_and_rng_identical=True,added_block_updates=updates))
  assert len(set(counts))==len(set(flops))==1
  if previous_count is not None:assert counts[0]-previous_count==plan['per_layer_parameters'][ds] and flops[0]>previous_flops
  previous_count=counts[0];previous_flops=flops[0]
refs=json.loads(Path(plan['reference_snapshot']).read_text())
for ref in refs:
 run=Path(ref['remote_run']);c=json.loads((run/'config.json').read_text());v=json.loads((run/'verification.json').read_text());digest=hashlib.sha256((run/'best_test.pt').read_bytes()).hexdigest();assert digest==ref['checkpoint_sha256']==v['checkpoint_sha256'];model=build_model(MixerConfig(**c['model'])).cuda().eval();checkpoint=torch.load(run/'best_test.pt',map_location='cpu');model.load_state_dict(checkpoint['model'],strict=True)
 data=CSSDialogueDataset(c['training']['pickle'],ref['dataset'],'test',dialogue_ids=c['test_dialogue_ids']);got=evaluate(model,DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues),'cuda:0');saved=json.loads((run/'best_test_predictions.json').read_text());assert got['labels']==saved['labels'] and got['predictions']==saved['predictions'];replays.append(dict(dataset=ref['dataset'],order=ref['block_order'],seed=ref['seed'],checkpoint_sha256=digest,exact_test_replay=True));del model,checkpoint;torch.cuda.empty_cache()
(root/'diagnostics/depth_verification.json').write_text(json.dumps(dict(state='verified',source_commit=plan['source_commit'],profiles=rows,reused_depth2_replays=replays,matrix_flops_definition='torch.profiler matrix/convolution count on identical actual two-dialogue padded batch; not runtime'),indent=2)+'\n');print('12 depth/order checks and 12 exact depth2 replays verified')
