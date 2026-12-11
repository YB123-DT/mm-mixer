"""Check six small no-L probes, then launch the frozen six-job queue."""
import hashlib,json,os,subprocess,time
from pathlib import Path
root=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueShortcutProbes_20261211');p=json.loads((root/'plan.json').read_text());python=p['python'];gpu='GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a'
assert not (root/'state.json').exists()
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True);selected=[r for r in rows.splitlines() if gpu in r];assert len(selected)==1 and selected[0].split(',')[0].strip()=='3' and int(selected[0].split(',')[2])>=8000
probe=[]
for j in p['jobs']:
 cmd=[python,str(root/'pipeline/train_centered.py'),'--plan',str(root/'plan.json'),'--job',j['id'],'--probe']
 with (root/'logs'/(j['id']+'_probe.log')).open('x') as f:subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=f,stderr=subprocess.STDOUT,check=True)
 proof=json.loads((root/'probes'/j['id']/'verification.json').read_text());assert proof['fresh_prediction_replay_exact'] and proof['state']=='verified';probe.append(proof);print('probe verified',j['id'],flush=True)
(root/'probe_verification.json').write_text(json.dumps(probe,indent=2)+'\n')
snapshot={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [root/'plan.json',*(root/'pipeline').glob('*.py')]};(root/'source_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
session='mm_shortcut_center_20261211';command=f"{python} -u {root}/pipeline/center_queue.py --plan {root}/plan.json > {root}/controller.log 2>&1"
subprocess.run(['tmux','new-session','-d','-s',session,command],check=True)
print(json.dumps(dict(session=session,command=command,server='biggpu',source_commit=p['reference_source_commit'])))
