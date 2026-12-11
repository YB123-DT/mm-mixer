"""Five precise M-axis controls with matched initialization and dropout draws."""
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
 for variant,mode in p['variants'].items():
  for seed in p['seeds']:
   for ds in ('iemocap','meld'):
    j=dict(p['datasets'][ds],id=f'{ds}_{variant}_seed{seed}',variant=variant,m_axis_variant='full',block_order=mode,dataset=ds,stage=0,seed=seed,state='queued',dim=256,synergy_mode='none',class_weight=False,class_weight_power=None)
    j.update(p['recipes'][ds]);jobs.append(j)
 return jobs


def parameter_delta(j):
 return {'none':-132114,'identity':-18,'diagonal':-12,'off_diagonal':-6,'full':0,'softmax':0,'gelu_residual':192,'swiglu_residual':288}[j['m_axis_variant']]


def build_command(p,j,out):
 cmd=base.build_command(p,j,out)+['--m-axis-variant',j['m_axis_variant'],'--block-order',j['block_order']]
 if p['model_fixed']['causal'] is False:cmd[cmd.index('--causal')]='--no-causal'
 if 'nonlinear_up_lr_multiplier' in p:cmd+=['--nonlinear-up-lr-multiplier',str(p['nonlinear_up_lr_multiplier'])]
 return cmd
def validate_result(p,j,v,c):
 assert c['model']['block_order']==c['training']['block_order']==j['block_order']
 assert c['model']['m_axis_variant']==c['training']['m_axis_variant']==c['effective_m_axis_variant']==j['m_axis_variant']
 assert c['parameter_count']==j['reference_parameter_count']+parameter_delta(j)
 assert c['training'].get('nonlinear_up_lr_multiplier',1.)==p.get('nonlinear_up_lr_multiplier',1.)
 legacy=dict(c,model={k:v for k,v in c['model'].items() if k not in ('m_axis_variant','block_order')})
 matched=dict(j,reference_parameter_count=c['parameter_count'])
 base.validate_result(p,matched,v,legacy)
 assert c['source_commit']==p['source_commit']


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);a=parser.parse_args();pp=Path(a.plan).resolve();p=json.loads(pp.read_text())
 protocols={
  'f1linear_m_axis_five_controls':dict(M0='none',M1='identity',M2='diagonal',M3='off_diagonal',M4='full'),
  'f1linear_m_axis_softmax':dict(M5='softmax'),
  'f1linear_m_axis_nonlinear':dict(M_GELU='gelu_residual',M_SwiGLU='swiglu_residual'),
  'f1linear_m_axis_up_lr':dict(M_GELU='gelu_residual',M_SwiGLU='swiglu_residual'),
  'f1linear_bidirectional':dict(BI='full'),
  'f1linear_block_order':dict(O1='O1',O2='O2',O3='O3')}
 assert p['protocol'] in protocols and p['server']=='biggpu' and p['seeds']==[0,1,42]
 expected_variants=protocols[p['protocol']]
 assert p['variants']==expected_variants and {g['index']:g['uuid'] for g in p['gpus']}==HEALTHY and 4 not in HEALTHY
 r=Path(p['root']);code=Path(p['code_root']);verifier=r/'pipeline/verify_result.py';commit=(r/'source_commit.txt').read_text().strip();assert commit==p['source_commit']
 assert hashlib.sha256(Path(p['reference_snapshot']).read_bytes()).hexdigest()==p['reference_sha256']
 proof_path=Path(p['probe_verification']['path']);assert hashlib.sha256(proof_path.read_bytes()).hexdigest()==p['probe_verification']['sha256']
 proof=json.loads(proof_path.read_text());assert proof['state']=='verified' and proof['source_commit']==commit and len(proof['runs'])==2*len(expected_variants)
 assert {(r['dataset'],r['variant']) for r in proof['runs']}=={(ds,v) for ds in ('iemocap','meld') for v in p['variants']}
 jobs=make_jobs(p);assert len(jobs)==len({j['id'] for j in jobs})==p['expected_fresh_runs'] and sum(j['epochs'] for j in jobs)==p['expected_fresh_epochs']
 if (r/'state.json').exists():raise FileExistsError('inspect existing queue before resubmission')
 files=[pp,Path(__file__).resolve(),REF,base.REF,verifier,proof_path,Path(p['reference_snapshot']),*(code/'dialogue_mixer').glob('*.py')]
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
