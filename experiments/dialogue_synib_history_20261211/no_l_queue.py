"""Persistent six independent unimodal seed0 references."""
import argparse,hashlib,importlib.util,json,os,subprocess,time
from pathlib import Path
arg=argparse.ArgumentParser();arg.add_argument('--plan',required=True);a=arg.parse_args();pp=Path(a.plan).resolve();p=json.loads(pp.read_text());root=Path(p['root'])
ref=Path(__file__).with_name('resource_reference.py');assert hashlib.sha256(ref.read_bytes()).hexdigest()==p['resource_reference_sha256']
s=importlib.util.spec_from_file_location('synib_resources',ref);resource=importlib.util.module_from_spec(s);s.loader.exec_module(resource)
assert {g['index']:g['uuid'] for g in p['gpus']}==resource.HEALTHY and 4 not in resource.HEALTHY
assert p['server']=='biggpu' and p['protocol']=='independent_no_l_once_seed0' and len(p['jobs'])==6
assert {(j['dataset'],j['modality'],j['seed']) for j in p['jobs']}=={(ds,m,0) for ds in ['iemocap','meld'] for m in 'tav'}
assert all((root/'probes'/j['id']/'verification.json').exists() for j in p['jobs'])
assert all(json.loads((root/'probes'/j['id']/'verification.json').read_text())['fresh_prediction_replay_exact'] for j in p['jobs'])
assert not (root/'state.json').exists(),'inspect existing state before resubmission'
files=[pp,ref,*(root/'pipeline').glob('*.py')];frozen={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
state=dict(state='running',reference_source_commit=p['reference_source_commit'],source_sha256=frozen,controller_pid=os.getpid(),started_at=time.time(),jobs={j['id']:dict(j,state='queued') for j in p['jobs']});processes={}
def save():
 f=root/'.state.tmp';f.write_text(json.dumps(state,indent=2)+'\n');f.replace(root/'state.json')
save();last=0
try:
 while True:
  assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==v for f,v in frozen.items())
  for name,proc in list(processes.items()):
   rc=proc.poll()
   if rc is None:continue
   j=state['jobs'][name];j.update(state='failed',returncode=rc,finished_at=time.time())
   if rc==0:
    folder=root/'runs'/name;result=json.loads((folder/'verification.json').read_text());config=json.loads((folder/'config.json').read_text());metrics=json.loads((folder/'best_test_metrics.json').read_text())
    assert result['state']=='verified' and result['id']==name and result['epochs']==j['epochs'] and not result['probe'] and result['fresh_prediction_replay_exact']
    assert config['downstream_temporal'] is False
    assert config['model']['modality']==j['modality'] and config['causal'] and config['training']['seed']==0 and config['training']['fresh_random_initialization']
    assert config['train_utterances']==j['train_utterances'] and config['test_utterances']==j['test_utterances']
    assert config['reference_source_commit']==p['reference_source_commit'] and config['pickle_sha256']==j['pickle_sha256']
    j.update(state='completed',metrics=metrics,verification=result)
   del processes[name];save()
  if all(j['state'] in ('completed','failed') for j in state['jobs'].values()):
   state.update(state='completed' if all(j['state']=='completed' for j in state['jobs'].values()) else 'failed',finished_at=time.time());save();break
  if time.time()-last>=p['launch_stagger_seconds']:
   pending=[j for j in state['jobs'].values() if j['state']=='queued']
   if pending:
    devices=resource.gpu_status();own={i:{str(proc.pid) for n,proc in processes.items() if state['jobs'][n]['gpu_index']==i} for i in resource.HEALTHY};index=resource.select_gpu(p,devices,own)
    if index is not None:
     j=pending[0];env=dict(CUDA_VISIBLE_DEVICES=resource.HEALTHY[index],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');cmd=[p['python'],'-u',str(root/'pipeline/train_no_l.py'),'--plan',str(pp),'--job',j['id']]
     with (root/'logs'/f"{j['id']}.log").open('x') as log:proc=subprocess.Popen(cmd,cwd=root/'pipeline',env=dict(os.environ,**env),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     processes[j['id']]=proc;j.update(state='running',pid=proc.pid,gpu_index=index,gpu_uuid=resource.HEALTHY[index],environment=env,command=cmd,started_at=time.time());last=time.time();save()
  time.sleep(p['poll_seconds'])
except BaseException as exc:
 state.update(state='controller_stopped',error=repr(exc),finished_at=time.time());save();raise
if state['state']!='completed':raise SystemExit(1)
