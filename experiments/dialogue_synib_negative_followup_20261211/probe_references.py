"""Two-epoch developer probes; never reported as independent model results."""
import concurrent.futures,json,os,subprocess,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text());root=Path(p['root'])
def run(j):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 with (root/'logs'/f"probe_{j['id']}.log").open('x') as f:subprocess.run([p['python'],str(root/'pipeline/train_reference.py'),'--plan',sys.argv[1],'--job',j['id'],'--probe'],env=env,cwd=root/'pipeline',stdout=f,stderr=subprocess.STDOUT,check=True)
 v=json.loads((root/'probes'/j['id']/'verification.json').read_text());assert v['state']=='verified' and v['probe'] and v['epochs']==2
 return dict(id=j['id'],state='verified')
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(run,p['jobs']))
(root/'probe_verification.json').write_text(json.dumps(dict(state='verified',reference_source_commit=p['reference_source_commit'],jobs=rows),indent=2)+'\n');print('six independent-reference developer probes verified')
