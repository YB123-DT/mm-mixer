"""Eight actual-feature two-epoch probes, never used as formal scores."""
import json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import run_grid as q
p=json.loads(Path(sys.argv[1]).read_text());r=Path(p['root']);code=Path(p['code_root']);sys.path.insert(0,str(code))
from dialogue_mixer.data import CSSDialogueDataset
proof=r/'diagnostics/probe_verification.json';assert not proof.exists();(r/'probes').mkdir(exist_ok=True)
for ds in ('iemocap','meld'):
 for split in ('train','test'):
  d=CSSDialogueDataset(p['datasets'][ds]['pickle'],ds,split)
  (r/'diagnostics'/f'{ds}_{split}_probe_ids.json').write_text(json.dumps(d.dialogue_ids[:2])+'\n')
jobs=[]
for ds in ('iemocap','meld'):
 template=next(j for j in q.make_jobs(p) if j['stage']==0 and j['dataset']==ds and j['seed']==0)
 for mode in ('none',*q.MODES.values()):jobs.append(dict(template,synergy_mode=mode,variant='probe_'+mode))
def run(j):
 name=j['dataset']+'_'+j['synergy_mode'];out=r/'probes'/name;cmd=q.build_command(p,j,out);cmd[cmd.index('--epochs')+1]='2'
 for split in ('train','test'):cmd+=['--'+split+'-ids',str(r/'diagnostics'/f"{j['dataset']}_{split}_probe_ids.json")]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=q.HEALTHY[2],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 with (r/'probes'/f'{name}.log').open('x') as log:
  subprocess.run(cmd,cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run([p['python'],str(r/'pipeline/verify_result.py'),'--code',str(code),'--run',str(out)],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 c=json.loads((out/'config.json').read_text());v=json.loads((out/'verification.json').read_text());assert c['source_commit']==(r/'source_commit.txt').read_text().strip()
 assert v['state']=='verified' and c['parameter_count']==j['reference_parameter_count']+q.delta_parameters(j)
 return dict(dataset=j['dataset'],mode=j['synergy_mode'],state='verified',output=str(out),parameter_count=c['parameter_count'],verification=v)
with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(run,jobs))
proof.write_text(json.dumps(dict(state='verified',source_commit=(r/'source_commit.txt').read_text().strip(),runs=rows,completed_at=time.time(),scope='two epochs, two training and two test dialogues; not formal scores'),indent=2)+'\n');print('eight_real_feature_probes_verified')
