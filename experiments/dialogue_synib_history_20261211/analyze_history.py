"""Strict-prefix history ranking and fixed-cohort L/pointwise comparisons."""
import csv,hashlib,json,statistics
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'results/dialogue_synib_negative_followup_20261211';DEST=ROOT/'results/dialogue_synib_history_20261211'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def previous_indices(speakers,t):
 assert 0<=t<len(speakers)
 return [j for j in range(t) if speakers[j]==speakers[t]]
def rank_history(rows,score):
 result=dict(eligible=len(rows),history_available=0,correct_side_preferred=0,wrong_side_preferred=0,ties=0)
 for row in rows:
  p=score(row)
  if p is None:continue
  result['history_available']+=1;t,a=row['T']['prediction'],row['A']['prediction'];correct,wrong=(t,a) if t==row['label'] else (a,t);diff=p[correct]-p[wrong]
  result['correct_side_preferred']+=diff>1e-12;result['wrong_side_preferred']+=diff< -1e-12;result['ties']+=abs(diff)<=1e-12
 k=result['correct_side_preferred'];n=k+result['wrong_side_preferred'];result['strict_preference_n']=n;result['win_rate_excluding_ties']=k/n if n else None
 return result
def comparison(full,other,meta,selected,classes):
 result=dict(n=len(selected),both_correct=0,both_wrong=0,L_correct_other_wrong=0,L_wrong_other_correct=0,changed_predictions=0,L_wrong_other_correct_after_same_speaker_shift=0,L_wrong_other_correct_predicting_previous_same_true_class=0)
 pairs=Counter();label_hurt=Counter()
 for key in selected:
  f,o=full[key],other[key];assert f['label']==o['label'] and f['available']==o['available'];y=f['label'];valid=f['available'];a=valid and f['prediction']==y;b=valid and o['prediction']==y
  result['both_correct']+=a and b;result['both_wrong']+=not a and not b;result['L_correct_other_wrong']+=a and not b;result['L_wrong_other_correct']+=not a and b;result['changed_predictions']+=f['prediction']!=o['prediction']
  if not a and b:
   d,t=key;same=previous_indices(meta[d]['speakers'],t)
   if same:
    old=meta[d]['labels'][same[-1]];result['L_wrong_other_correct_after_same_speaker_shift']+=old!=y;result['L_wrong_other_correct_predicting_previous_same_true_class']+=old!=y and f['prediction']==old
   label_hurt[classes[y]]+=1;pairs[classes[o['prediction']]+' -> '+classes[f['prediction']]]+=1
 result['L_wrong_other_correct_labels']=dict(label_hurt);result['L_wrong_other_correct_prediction_changes']=dict(pairs)
 return result
def main():
 output_cases=[]
 audit=json.loads((DEST/'intervention/audit.json').read_text());assert audit['state']=='verified' and not audit['training'];mp=DEST/'intervention/dialogue_metadata.json';assert sha(mp)==audit['metadata_sha256'];metadata=json.loads(mp.read_text())
 with (OLD/'conflict_confidence_cases.csv').open(newline='') as f:oldcases=list(csv.DictReader(f))
 groups={};rows_by_ds={};skips={};classes_by_ds={};artifacts={str(mp.relative_to(ROOT)):sha(mp)}
 for ds in ['iemocap','meld']:
  models={}
  for m in 'TAV':
   path=OLD/'confidence'/f'{ds}_{m}_seed0.json';obj=json.loads(path.read_text());models[m]={(r['dialogue_id'],r['utterance_index']):r for r in obj['rows']};classes_by_ds[ds]=obj['classes'];artifacts[str(path.relative_to(ROOT))]=sha(path)
   skip_path=DEST/'intervention'/f'{ds}_{m}_seed0.json';s=json.loads(skip_path.read_text());proof=next(x for x in audit['runs'] if x['job']==f'{ds}_{m}_seed0');assert sha(skip_path)==proof['output_sha256'];skips[ds,m]={(r['dialogue_id'],r['utterance_index']):r for r in s['rows']}
   assert set(skips[ds,m])==set(models[m])
  ids=set(models['T']);assert all(set(v)==ids for v in models.values());rows={}
  for key in sorted(ids):
   d,t=key;meta=metadata[ds][d];y=meta['labels'][t];assert all(v[key]['label']==y for v in models.values());same=previous_indices(meta['speakers'],t)
   rows[key]=dict(key=key,label=y,label_name=classes_by_ds[ds][y],previous_same=same[-1] if same else None,same_history=same,previous_any=t-1 if t else None,metadata=meta,**{m:models[m][key] for m in 'TAV'})
  rows_by_ds[ds]=rows
  for group in sorted({r['group'] for r in oldcases if r['dataset']==ds}):
   selected={(r['dialogue_id'],int(r['utterance_index'])) for r in oldcases if r['dataset']==ds and r['group']==group};cohort=[rows[key] for key in sorted(selected)];decisive=[r for r in cohort if r['T']['available'] and r['A']['available'] and r['T']['prediction']!=r['A']['prediction'] and ((r['T']['prediction']==r['label'])!=(r['A']['prediction']==r['label']))]
   def hardlabel(r,index):
    if index is None:return None
    p=[0.]*len(classes_by_ds[ds]);p[r['metadata']['labels'][index]]=1.;return p
   def history_distribution(r,indices,modalities):
    if not indices:return None
    values=[]
    for j in indices:
     for m in modalities:
      x=models[m][r['key'][0],j]
      if x['available']:values.append(x['probabilities'])
    return [statistics.mean(x[c] for x in values) for c in range(len(classes_by_ds[ds]))] if values else None
   def consensus(r):
    j=r['previous_same']
    if j is None:return None
    t,a=(models[m][r['key'][0],j] for m in 'TA')
    if not(t['available'] and a['available'] and t['prediction']==a['prediction']):return None
    p=[0.]*len(classes_by_ds[ds]);p[t['prediction']]=1.;return p
   def same_true_distribution(r):
    if not r['same_history']:return None
    c=Counter(r['metadata']['labels'][i] for i in r['same_history']);return [c[i]/len(r['same_history']) for i in range(len(classes_by_ds[ds]))]
   methods={'oracle_previous_same_true':lambda r:hardlabel(r,r['previous_same']),'oracle_previous_any_true':lambda r:hardlabel(r,r['previous_any']),'oracle_same_prefix_true_distribution':same_true_distribution,'pred_previous_same_TA_mean':lambda r:history_distribution(r,[] if r['previous_same'] is None else [r['previous_same']],'TA'),'pred_previous_same_TAV_mean':lambda r:history_distribution(r,[] if r['previous_same'] is None else [r['previous_same']],'TAV'),'pred_previous_same_TA_consensus':consensus,'pred_same_prefix_TA_mean':lambda r:history_distribution(r,r['same_history'],'TA')}
   for m in 'TAV':methods['pred_previous_same_'+m]=lambda r,m=m:history_distribution(r,[] if r['previous_same'] is None else [r['previous_same']],m)
   continued=[r for r in decisive if r['previous_same'] is not None and r['metadata']['labels'][r['previous_same']]==r['label']];shifted=[r for r in decisive if r['previous_same'] is not None and r['metadata']['labels'][r['previous_same']]!=r['label']]
   groups[f'{ds}/{group}']=dict(n=len(cohort),decisive_TA=len(decisive),T_correct_A_wrong=sum(r['T']['prediction']==r['label'] for r in decisive),A_correct_T_wrong=sum(r['A']['prediction']==r['label'] for r in decisive),same_speaker_continuation_n=len(continued),same_speaker_shift_n=len(shifted),no_previous_same_n=sum(r['previous_same'] is None for r in decisive),history_rank={name:rank_history(decisive,f) for name,f in methods.items()},history_rank_on_shifts={name:rank_history(shifted,f) for name,f in methods.items() if name.startswith('pred_')},history_rank_on_continuations={name:rank_history(continued,f) for name,f in methods.items() if name.startswith('pred_')},skip_L={m:comparison(models[m],skips[ds,m],metadata[ds],selected,classes_by_ds[ds]) for m in 'TAV'})
   known=[r for r in decisive if r['previous_same'] is not None]
   def current_reliability(r,metric,direction):
    p=[0.]*len(classes_by_ds[ds])
    for m in 'TA':p[r[m]['prediction']]=direction*r[m][metric]
    return p
   groups[f'{ds}/{group}']['current_reliability_on_same_history_available']={name:rank_history(known,lambda r,k=k,d=d:current_reliability(r,k,d)) for name,k,d in [('confidence','confidence',1),('low_entropy','normalized_entropy',-1),('top_gap','top1_top2',1)]}
   for r in cohort:
    record=dict(dataset=ds,group=group,dialogue_id=r['key'][0],utterance_index=r['key'][1],label=r['label'],label_name=r['label_name'],previous_same=r['previous_same'],previous_same_true=None if r['previous_same'] is None else r['metadata']['labels'][r['previous_same']],TA_decisive=r in decisive)
    for m in 'TAV':record[m+'_L_prediction']=r[m]['prediction'];record[m+'_skipL_prediction']=skips[ds,m][r['key']]['prediction']
    for name,f in methods.items():
     scores=f(r);record[name+'_T_score']=None if scores is None else scores[r['T']['prediction']];record[name+'_A_score']=None if scores is None else scores[r['A']['prediction']]
    output_cases.append(record)
 result=dict(state='verified',training_in_history_ranking=False,independent_reference_seed=0,history_is_strict_prefix=True,cohort_fixed_from_previous_M4_audit=True,input_sha256=artifacts,groups=groups)
 (DEST/'history_consistency.json').write_text(json.dumps(result,indent=2)+'\n')
 with (DEST/'history_cases.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(output_cases[0]),lineterminator='\n');w.writeheader();w.writerows(output_cases)
 print(json.dumps({k:{'n':v['n'],'decisive':v['decisive_TA'],'history':{n:v['history_rank'][n] for n in ['oracle_previous_same_true','pred_previous_same_TA_mean','pred_previous_same_TA_consensus']},'skip_L':v['skip_L']} for k,v in groups.items() if not k.endswith('all_test')},indent=2))
if __name__=='__main__':main()
