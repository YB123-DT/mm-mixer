"""Second MELD-only LR refinement reusing the audited frozen model and verifier."""
import argparse,hashlib,importlib.util,json,os,subprocess,time
from pathlib import Path
REFERENCE_SHA256='570aa61e7bdfe41b764f1a3631ea92ddb89ff476122db249e041f8000107afc9'
REF=Path(__file__).with_name('staged_queue_reference.py')
if not REF.exists():REF=Path(__file__).parent.parent/'dialogue_css_regularization_synergy_20261211/run_grid.py'
assert hashlib.sha256(REF.read_bytes()).hexdigest()==REFERENCE_SHA256
spec=importlib.util.spec_from_file_location('frozen_lr_reference',REF);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
HEALTHY=base.HEALTHY;TERMINAL=base.TERMINAL


def make_jobs(p):
 jobs=[]
 for lr in p['learning_rates']:
  for seed in p['seeds']:
   tag='LR'+format(lr,'.8f').rstrip('0').replace('.','p')
   j=dict(p['datasets']['meld'],id=f'meld_{tag}_seed{seed}',variant=tag,dataset='meld',stage=0,seed=seed,state='queued',dim=256,dropout=.4,modality_dropout=0.,synergy_mode='none',class_weight=False,class_weight_power=None)
   j['lr']=lr;jobs.append(j)
 return jobs


def build_command(p,j,out):return base.build_command(p,j,out)
def validate_result(p,j,v,c):
 base.validate_result(p,j,v,c)
 assert c['source_commit']==p['source_commit'] and c['parameter_count']==2278271


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);a=parser.parse_args();pp=Path(a.plan).resolve();p=json.loads(pp.read_text())
 assert p['protocol']=='meld_f1linear_lr_only_refinement2' and p['server']=='biggpu' and p['seeds']==[0,1,42]
 assert p['learning_rates']==[.000025,.0000625,.0000875] and {g['index']:g['uuid'] for g in p['gpus']}==HEALTHY and 4 not in HEALTHY
 r=Path(p['root']);code=Path(p['code_root']);verifier=r/'pipeline/verify_result.py';commit=(r/'source_commit.txt').read_text().strip();assert commit==p['source_commit']
 assert hashlib.sha256(Path(p['reference_snapshot']).read_bytes()).hexdigest()==p['reference_summary_sha256']
 source=json.loads((r/'diagnostics/source_reuse.json').read_text());assert source['state']=='verified' and source['source_commit']==commit
 for name,digest in source['model_sha256'].items():assert hashlib.sha256((code/'dialogue_mixer'/name).read_bytes()).hexdigest()==digest
 assert hashlib.sha256(verifier.read_bytes()).hexdigest()==source['verifier_sha256']
 jobs=make_jobs(p);assert len(jobs)==len({j['id'] for j in jobs})==9 and sum(j['epochs'] for j in jobs)==450
 if (r/'state.json').exists():raise FileExistsError('inspect existing queue before resubmission')
 files=[pp,Path(__file__).resolve(),REF,base.REF,verifier,r/'diagnostics/source_reuse.json',Path(p['reference_snapshot']),*(code/'dialogue_mixer').glob('*.py')]
 def hashes():return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
 frozen=hashes();state=dict(state='running',plan=p,source_commit=commit,source_sha256=frozen,controller_pid=os.getpid(),started_at=time.time(),jobs={j['id']:j for j in jobs});processes={}
 def save():
  f=r/'.state.tmp';f.write_text(json.dumps(state,indent=2)+'\n');f.replace(r/'state.json')
 def launch(cmd,env,path):
  with path.open('x') as f:return subprocess.Popen(cmd,cwd=code,env=dict(os.environ,**env),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 save();last=0
 try:
  while True:
   assert hashes()==frozen and (r/'source_commit.txt').read_text().strip()==commit
   for name,proc in list(processes.items()):
    rc=proc.poll()
    if rc is None:continue
    j=state['jobs'][name]
    if j['state']=='running' and rc==0:
     cmd=[p['python'],str(verifier),'--code',str(code),'--run',j['output']];child=launch(cmd,j['environment'],r/'logs'/f'{name}_verify.log')
     j.update(state='verifying',training_returncode=0,training_finished_at=time.time(),verification_pid=child.pid,verification_command=cmd);processes[name]=child;save();continue
    verifying=j['state']=='verifying';j.update(state='failed',finished_at=time.time(),failure='verification failed' if verifying else 'training failed');j['verification_returncode' if verifying else 'training_returncode']=rc
    if verifying and rc==0:
     try:
      v=json.loads((Path(j['output'])/'verification.json').read_text());c=json.loads((Path(j['output'])/'config.json').read_text());validate_result(p,j,v,c)
      j.update(state='completed',result=v,parameter_count=c['parameter_count']);j.pop('failure')
     except (AssertionError,KeyError,ValueError,OSError) as e:j['failure']=repr(e)
    del processes[name];save()
   records=list(state['jobs'].values())
   if all(j['state'] in TERMINAL for j in records) and not processes:
    state.update(state='completed' if all(j['state']=='completed' for j in records) else 'failed',finished_at=time.time());save();return 0 if state['state']=='completed' else 1
   pending=[j for j in records if j['state']=='queued']
   if pending and time.time()-last>=p['launch_stagger_seconds']:
    devices=base.gpu_status();own={i:{str(proc.pid) for n,proc in processes.items() if state['jobs'][n]['gpu_index']==i} for i in HEALTHY};i=base.select_gpu(p,devices,own)
    if i is not None:
     j=pending[0];out=r/'runs'/j['id'];assert not out.exists();env=dict(CUDA_VISIBLE_DEVICES=HEALTHY[i],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
     cmd=build_command(p,j,out);child=launch(cmd,env,r/'logs'/f"{j['id']}.log");j.update(state='running',pid=child.pid,output=str(out),command=cmd,environment=env,gpu_index=i,gpu_uuid=HEALTHY[i],started_at=time.time(),free_mib_before_launch=devices[i]['free_mib']);processes[j['id']]=child;last=time.time();save()
   time.sleep(p['poll_seconds'])
 except BaseException as e:state.update(state='controller_stopped',error=repr(e),stopped_at=time.time());save();raise

if __name__=='__main__':raise SystemExit(main())
