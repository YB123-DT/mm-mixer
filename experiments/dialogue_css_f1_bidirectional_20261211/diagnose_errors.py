"""Compare current BI versus frozen causal M4 predictions; no new training."""
import hashlib,json,pickle,sys
from pathlib import Path
root=Path(sys.argv[1]);p=json.loads((root/'pipeline/plan.json').read_text());refs=json.loads(Path(p['reference_snapshot']).read_text());state=json.loads((root/'state.json').read_text());assert state['state']=='completed';cache={};rows=[]
for j in state['jobs'].values():
 ds=j['dataset'];seed=j['seed'];ref=next(r for r in refs if r['dataset']==ds and r['seed']==seed);a=Path(ref['output']);b=Path(j['output']);c=json.loads((a/'config.json').read_text());bc=json.loads((b/'config.json').read_text())
 assert c['test_dialogue_ids']==bc['test_dialogue_ids'] and c['pickle_sha256']==bc['pickle_sha256']
 if ds not in cache:
  path=Path(c['training']['pickle']);assert hashlib.sha256(path.read_bytes()).hexdigest()==c['pickle_sha256']
  with path.open('rb') as f:cache[ds]=pickle.load(f,encoding='latin1')[2]
 labels=cache[ds];expected=[];groups=[]
 for dia in c['test_dialogue_ids']:
  y=[int(v) for v in labels[dia]];expected+=y;groups+=['first' if t==0 else 'adjacent_shift' if value!=y[t-1] else 'adjacent_same' for t,value in enumerate(y)]
 pred=json.loads((a/'best_test_predictions.json').read_text());bi=json.loads((b/'best_test_predictions.json').read_text());assert expected==pred['labels']==bi['labels'];stats={}
 for g in ['all','first','adjacent_shift','adjacent_same']:
  inds=[i for i,v in enumerate(groups) if g=='all' or v==g];n=len(inds)
  ec=sum(pred['predictions'][i]!=expected[i] for i in inds);eb=sum(bi['predictions'][i]!=expected[i] for i in inds)
  harmed=sum(pred['predictions'][i]==expected[i] and bi['predictions'][i]!=expected[i] for i in inds);rescued=sum(pred['predictions'][i]!=expected[i] and bi['predictions'][i]==expected[i] for i in inds);assert eb-ec==harmed-rescued
  stats[g]=dict(n=n,causal_errors=ec,bidirectional_errors=eb,causal_error_rate=ec/n,bidirectional_error_rate=eb/n,error_rate_change_pp=100*(eb-ec)/n,causal_correct_bi_wrong=harmed,causal_wrong_bi_correct=rescued)
 classes=c['classes'];matrices={}
 for name,v in [('causal_M4',pred),('bidirectional',bi)]:
  cm=[[0]*len(classes) for _ in classes]
  for truth,guess in zip(expected,v['predictions']):cm[truth][guess]+=1
  assert sum(map(sum,cm))==len(expected);matrices[name]=cm
 rows.append(dict(dataset=ds,seed=seed,classes=classes,groups=stats,confusion_matrices_true_rows_pred_columns=matrices))
proof=dict(state='verified',scope='current F1-linear BI versus matched causal M4; Test only; adjacent-label shift excludes first utterances and may span speakers',rows=rows)
(root/'diagnostics/bidirectional_error_audit.json').write_text(json.dumps(proof,indent=2)+'\n');print('six_current_bidirectional_error_audits_verified')
