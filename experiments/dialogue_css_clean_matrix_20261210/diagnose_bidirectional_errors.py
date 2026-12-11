import json,pickle,hashlib
from pathlib import Path
root=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_CleanMatrix_20261210/runs');cache={};rows=[]
for ds in ['iemocap','meld']:
 for seed in [0,1,42]:
  a=root/f'{ds}_C1_seed{seed}';b=root/f'{ds}_C4_seed{seed}';c=json.loads((a/'config.json').read_text());bc=json.loads((b/'config.json').read_text())
  assert c['test_dialogue_ids']==bc['test_dialogue_ids'] and c['pickle_sha256']==bc['pickle_sha256']
  if ds not in cache:
   path=Path(c['training']['pickle']);assert hashlib.sha256(path.read_bytes()).hexdigest()==c['pickle_sha256']
   with path.open('rb') as f:cache[ds]=pickle.load(f,encoding='latin1')[2]
  labels=cache[ds];expected=[];groups=[]
  for dia in c['test_dialogue_ids']:
   y=[int(v) for v in labels[dia]];expected+=y;groups+=['first' if t==0 else 'adjacent_shift' if value!=y[t-1] else 'adjacent_same' for t,value in enumerate(y)]
  p=json.loads((a/'best_test_predictions.json').read_text());q=json.loads((b/'best_test_predictions.json').read_text());assert expected==p['labels']==q['labels']
  stats={}
  for g in ['all','first','adjacent_shift','adjacent_same']:
   inds=[i for i,v in enumerate(groups) if g=='all' or v==g];n=len(inds)
   ec=sum(p['predictions'][i]!=expected[i] for i in inds);eb=sum(q['predictions'][i]!=expected[i] for i in inds)
   harmed=sum(p['predictions'][i]==expected[i] and q['predictions'][i]!=expected[i] for i in inds);rescued=sum(p['predictions'][i]!=expected[i] and q['predictions'][i]==expected[i] for i in inds)
   stats[g]=dict(n=n,causal_errors=ec,bidirectional_errors=eb,causal_error_rate=ec/n,bidirectional_error_rate=eb/n,error_rate_change_pp=100*(eb-ec)/n,causal_correct_bi_wrong=harmed,causal_wrong_bi_correct=rescued)
  rows.append(dict(dataset=ds,seed=seed,source_commit=c['source_commit'],groups=stats))
print(json.dumps(dict(scope='Historical Clean C1/C4 weighted-sum models; adjacent shift excludes first utterances',rows=rows)))
