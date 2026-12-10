"""Finite, CPU-only diagnostic evaluation for the twelve signed-group runs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np

ROOT=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExtendedAxes_20261210')
DEST=ROOT/'diagnostics'
PYTHON='/data2/yb/reproduction_envs/s0/bin/python'
PIPELINE=ROOT/'pipeline/group_diagnostics.py'
CODE=ROOT/'code'
STATE=DEST/'state.json'
ENV={'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()

def validate(job):
 path=DEST/(job['id']+'.json');r=json.loads(path.read_text());g=16 if job['variant']=='M16' else 256
 assert r['state']=='verified' and r['diagnostic_prediction_replay_exact']
 assert r['source_commit']==state['source_commit'] and r['seed']==job['seed'] and r['dataset']==job['dataset'] and r['groups']==g
 assert r['diagnostic_script_sha256']==state['pipeline_sha256']
 proof=json.loads((Path(job['run'])/'verification.json').read_text())
 assert r['checkpoint_sha256']==proof['checkpoint_sha256'] and r['metrics']=={k:proof['selected'][k] for k in r['metrics']}
 side=r['pairwise_archive'];assert Path(side['filename']).name==side['filename']
 npz=DEST/side['filename'];assert digest(npz)==side['sha256'] and side['dtype']=='float64'
 with np.load(npz,allow_pickle=False) as arrays:
  assert set(arrays.files)==set(side['arrays'])
  for k in arrays.files:
   a=arrays[k];assert a.shape==tuple(side['arrays'][k])==(g,g) and a.dtype==np.float64 and np.isfinite(a).all()
   assert (a>=-1).all() and (a<=1).all()
 assert len(r['blocks'])==2
 summaries=[]
 for b in r['blocks']:
  m,c=b['matrix'],b['output_contributions'];assert m['groups']==g and m['initial_groups_identical']
  assert 'weights' not in m and 'initial_shared_matrix' not in m
  for k in ('frobenius_norm_per_group','initial_frobenius_norm_per_group','parameter_update_frobenius_norm_per_group','relative_parameter_update_per_group'):
   assert len(m[k])==g and np.isfinite(m[k]).all()
  assert c['group_channel_width']==256//g and c['batches_observed']>0 and c['active_feature_elements_per_group']>0
  for k in ('m_residual_update_rms_per_group','pre_m_input_rms_per_group','value_projection_rms_per_group','residual_to_input_rms_ratio_per_group','fraction_of_total_m_update_squared_norm_per_group'):
   assert len(c[k])==g and np.isfinite(c[k]).all()
  assert np.asarray(c['m_residual_update_rms_per_group_and_target_modality']).shape==(g,3)
  summaries.append({'block':b['block'],'updated_groups':m['updated_groups'],'groups':g,
   'matrix_cosine_mean':m['pairwise_matrix_cosine']['mean'],'matrix_cosine_min':m['pairwise_matrix_cosine']['minimum'],
   'update_cosine_mean':m['pairwise_parameter_update_cosine']['mean'],
   'matrix_update_frobenius_mean':float(np.mean(m['parameter_update_frobenius_norm_per_group'])),
   'residual_rms_min':float(np.min(c['m_residual_update_rms_per_group'])),'residual_rms_max':float(np.max(c['m_residual_update_rms_per_group'])),
   'residual_rms_mean':float(np.mean(c['m_residual_update_rms_per_group'])),
   'residual_to_input_mean':float(np.mean(c['residual_to_input_rms_ratio_per_group']))})
 return {'json':str(path),'json_sha256':digest(path),'npz':str(npz),'npz_sha256':digest(npz),
  'diagnostic_prediction_replay_exact':True,'test_samples':r['test_samples'],'groups':g,'blocks':summaries,
  'all_groups_updated':all(b['updated_groups']==g for b in summaries)}

if STATE.exists():raise FileExistsError('existing diagnostic controller state; inspect instead of resubmitting')
formal=json.loads((ROOT/'state.json').read_text());chosen=[j for j in formal['jobs'].values() if j['variant'] in ('M16','M256')]
assert len(chosen)==12 and all(j['state']=='completed' for j in chosen)
for j in chosen:
 for p in (DEST/(j['id']+'.json'),DEST/(j['id']+'_pairwise.npz'),DEST/(j['id']+'.log')):
  if p.exists():raise FileExistsError(p)
state={'protocol':'signed_group_cpu_diagnostics','state':'running','source_commit':formal['source_commit'],
 'started_at':time.time(),'controller_pid':os.getpid(),'max_parallel':2,'environment':ENV,
 'pipeline_sha256':digest(PIPELINE),'controller_script_sha256':digest(__file__),
 'jobs':{j['id']:{'id':j['id'],'dataset':j['dataset'],'variant':j['variant'],'seed':j['seed'],'run':j['output'],'state':'queued'} for j in chosen}}

def save(initial=False):
 t=DEST/f'.state.{os.getpid()}.tmp';t.write_text(json.dumps(state,indent=2)+'\n')
 if initial:os.link(t,STATE);t.unlink()
 else:t.replace(STATE)

save(initial=True);processes={}
try:
 while True:
  assert digest(PIPELINE)==state['pipeline_sha256'],'diagnostic pipeline changed'
  for name,proc in list(processes.items()):
   rc=proc.poll()
   if rc is None:continue
   job=state['jobs'][name];job.update(returncode=rc,finished_at=time.time(),state='failed')
   if rc==0:
    try:job['result']=validate(job);job['state']='completed'
    except Exception as e:job['failure']='artifact verification: '+repr(e)
   else:
    job['failure']='diagnostic process failed; no retry';job['log_tail']=(DEST/(name+'.log')).read_text()[-3500:]
   del processes[name];save()
  queued=[j for j in state['jobs'].values() if j['state']=='queued']
  if not queued and not processes:
   state.update(state='completed' if all(j['state']=='completed' for j in state['jobs'].values()) else 'failed',finished_at=time.time());save();break
  for job in queued[:max(0,2-len(processes))]:
   command=[PYTHON,str(PIPELINE),'--code',str(CODE),'--run',job['run'],'--output',str(DEST/(job['id']+'.json')),'--device','cpu']
   with (DEST/(job['id']+'.log')).open('x') as log:
    child=subprocess.Popen(command,cwd=CODE,env=dict(os.environ,**ENV),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   job.update(state='running',pid=child.pid,command=command,environment=ENV,started_at=time.time());processes[job['id']]=child;save()
  time.sleep(2)
except BaseException as e:
 state.update(state='controller_stopped',error=repr(e),stopped_at=time.time());save();raise
