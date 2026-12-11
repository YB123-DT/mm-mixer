"""Actual-input order/FLOP audit and exact replays of all reused O0 checkpoints."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args();plan=json.loads(Path(args.plan).read_text());root=Path(plan['root']);sys.path.insert(0,plan['code_root'])
import torch
from torch.utils.data import DataLoader
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import evaluate,validate_biggpu_devices
validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True));torch.set_num_threads(1)
rows=[];replays=[];expected={'O0':'LMDMLD','O1':'LMDLMD','O2':'MLDMLD','O3':'MLDLMD'}
for ds in ['iemocap','meld']:
 baseline=Path(plan['baseline_root'])/'runs'/f'{ds}_M4_seed0';cfg=json.loads((baseline/'config.json').read_text());data=CSSDialogueDataset(cfg['training']['pickle'],ds,'test',dialogue_ids=cfg['test_dialogue_ids']);batch=collate_dialogues([data[0],data[1]]);reference=None;rng=None;counts=[];flops=[]
 for order in expected:
  torch.manual_seed(123);model=build_model(MixerConfig(**dict(cfg['model'],block_order=order))).eval();current=model.state_dict();count=sum(p.numel() for p in model.parameters());counts.append(count)
  if reference is None:reference={k:v.clone() for k,v in current.items()};rng=torch.get_rng_state()
  else:
   assert torch.equal(rng,torch.get_rng_state()) and current.keys()==reference.keys();assert all(torch.equal(current[k],v) for k,v in reference.items())
  calls=[];handles=[]
  for b in model.blocks:
   for name,part in [('L',b.temporal),('M',b.modality),('D',b.ffn)]:handles.append(part.register_forward_pre_hook(lambda module,args,name=name:calls.append(name)))
  with torch.inference_mode(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:output=model(batch)
  for h in handles:h.remove()
  assert ''.join(calls)==expected[order];nflops=sum(x.flops for x in prof.key_averages());assert nflops>0;flops.append(nflops);assert output['hidden'][~output['physical_available']].count_nonzero()==0
  rows.append(dict(dataset=ds,order=order,trace=''.join(calls),parameters=count,matrix_flops_profiled_batch=nflops,valid_utterances=int(batch['umask'].sum()),batch_shape=list(batch['umask'].shape),initialization_and_rng_identical_to_O0=True))
 assert len(set(counts))==len(set(flops))==1
 for seed in [0,1,42]:
  run=Path(plan['baseline_root'])/'runs'/f'{ds}_M4_seed{seed}';c=json.loads((run/'config.json').read_text());v=json.loads((run/'verification.json').read_text());ckpt=torch.load(run/'best_test.pt',map_location='cpu');model=build_model(MixerConfig(**c['model'])).cuda().eval();model.load_state_dict(ckpt['model'],strict=True);digest=hashlib.sha256((run/'best_test.pt').read_bytes()).hexdigest();assert digest==v['checkpoint_sha256']
  got=evaluate(model,DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_dialogues),'cuda:0');saved=json.loads((run/'best_test_predictions.json').read_text());assert got['labels']==saved['labels'] and got['predictions']==saved['predictions'];replays.append(dict(dataset=ds,seed=seed,checkpoint_sha256=digest,exact_test_replay=True,weighted_f1=got['weighted_f1'],accuracy=got['accuracy']));del model;torch.cuda.empty_cache()
result=dict(state='verified',source_commit=plan['source_commit'],matrix_flops_definition='torch.profiler CPU matrix/convolution arithmetic on identical real two-dialogue batch, eval; not inference runtime',orders=rows,reused_O0_replays=replays);(root/'diagnostics/order_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
