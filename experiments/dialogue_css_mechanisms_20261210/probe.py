"""Actual-feature two-epoch smoke runs; these scores are never formal results."""
import json,os,subprocess,sys,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import run_grid as q
plan=json.loads(Path(sys.argv[1]).read_text());root=Path(plan['root']);code=Path(plan['code_root'])
sys.path.insert(0,str(code))
from dialogue_mixer.data import CSSDialogueDataset
proof=root/'diagnostics/probe_verification.json';assert not proof.exists()
(root/'diagnostics').mkdir(exist_ok=True);(root/'probes').mkdir(exist_ok=True)
commit=(root/'source_commit.txt').read_text().strip()
for ds in ('iemocap','meld'):
 for split in ('train','test'):
  data=CSSDialogueDataset(plan['datasets'][ds]['pickle'],ds,split)
  ids=data.dialogue_ids[:2]
  (root/'diagnostics'/f'{ds}_{split}_probe_ids.json').write_text(json.dumps(ids)+'\n')
def one(job):
 name=job['dataset']+'_'+job['variant'];out=root/'probes'/name
 command=q.build_command(plan,job,out);command[command.index('--epochs')+1]='2'
 for split in ('train','test'):
  command+=['--'+split+'-ids',str(root/'diagnostics'/f"{job['dataset']}_{split}_probe_ids.json")]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=q.HEALTHY[3],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 with (root/'probes'/f'{name}.log').open('x') as log:
  subprocess.run(command,cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run([plan['python'],str(root/'pipeline/verify_result.py'),'--code',str(code),'--run',str(out)],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 cfg=json.loads((out/'config.json').read_text());v=json.loads((out/'verification.json').read_text())
 assert v['state']=='verified' and v['epochs']==2 and v['fresh_prediction_replay_exact']
 assert cfg['source_commit']==commit and cfg['parameter_count']==job['reference_parameter_count']+q.expected_delta(job)
 return dict(dataset=job['dataset'],variant=job['variant'],state='verified',output=str(out),parameter_count=cfg['parameter_count'],verification=v)
jobs=[j for j in q.make_jobs(plan) if j['seed']==0]
with ThreadPoolExecutor(max_workers=2) as pool: rows=list(pool.map(one,jobs))
result=dict(state='verified',source_commit=commit,runs=rows,completed_at=time.time(),scope='two epochs, two training dialogues and two test dialogues; not formal scores',gpu_index=3,gpu_uuid=q.HEALTHY[3])
proof.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
