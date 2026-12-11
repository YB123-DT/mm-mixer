"""Paired reliability ranking on predefined stable buckets; no fitted thresholds."""
import csv,hashlib,json,math,statistics
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEST=ROOT/'results/dialogue_synib_negative_followup_20261211'
METRICS={'confidence':1,'normalized_entropy':-1,'top1_top2':1}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def wilson(k,n):
 if not n:return None
 z=1.96;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [max(0,c-h),min(1,c+h)]
def compare(rows,left,right):
 eligible=[r for r in rows if r[left]['available'] and r[right]['available']]
 disagree=[r for r in eligible if r[left]['prediction']!=r[right]['prediction']]
 decisive=[r for r in disagree if (r[left]['prediction']==r['label'])!=(r[right]['prediction']==r['label'])]
 summaries={}
 for metric,direction in METRICS.items():
  good=[];bad=[];hit=tie=0
  for row in decisive:
   a,b=row[left],row[right]
   correct,wrong=(a,b) if a['prediction']==row['label'] else (b,a)
   good.append(correct[metric]);bad.append(wrong[metric]);delta=direction*(correct[metric]-wrong[metric]);hit+=delta>1e-12;tie+=abs(delta)<=1e-12
  # Overall disagreement routing cannot know whether either modality is correct.
  selector_correct=0.;selector_ties=0
  for row in disagree:
   a,b=row[left],row[right];diff=direction*(a[metric]-b[metric]);ca=a['prediction']==row['label'];cb=b['prediction']==row['label']
   selector_correct+=float(ca if diff>1e-12 else cb) if abs(diff)>1e-12 else .5*(ca+cb);selector_ties+=abs(diff)<=1e-12
  summaries[metric]=dict(correct_side_higher_reliability_n=hit,ties=tie,denominator=len(decisive),win_rate=hit/len(decisive) if decisive else None,win_rate_wilson95=wilson(hit,len(decisive)),correct_mean=statistics.mean(good) if good else None,wrong_mean=statistics.mean(bad) if bad else None,paired_correct_minus_wrong_mean=statistics.mean([a-b for a,b in zip(good,bad)]) if good else None,paired_correct_minus_wrong_median=statistics.median([a-b for a,b in zip(good,bad)]) if good else None,selector_correct_on_all_disagreements=selector_correct,selector_ties_on_all_disagreements=selector_ties)
 return dict(total=len(rows),both_available=len(eligible),disagree=len(disagree),exactly_one_correct=len(decisive),left_correct_right_wrong=sum(r[left]['prediction']==r['label'] for r in decisive),right_correct_left_wrong=sum(r[right]['prediction']==r['label'] for r in decisive),both_wrong_disagree=len(disagree)-len(decisive),left_correct_on_all_disagreements=sum(r[left]['prediction']==r['label'] for r in disagree),right_correct_on_all_disagreements=sum(r[right]['prediction']==r['label'] for r in disagree),label_counts=dict(Counter(r['label_name'] for r in rows)),metrics=summaries)
def main():
 confidence=DEST/'confidence';audit=json.loads((confidence/'audit.json').read_text());assert audit['state']=='verified' and len(audit['runs'])==6 and not audit['training']
 allrows={};input_hashes={};cases=[];groups={}
 with (DEST/'stable_bucket_margins.csv').open(newline='') as f:buckets=list(csv.DictReader(f))
 for ds in ['iemocap','meld']:
  models={}
  for m in 'TAV':
   path=confidence/f'{ds}_{m}_seed0.json';obj=json.loads(path.read_text());proof=next(r for r in audit['runs'] if r['job']==obj['job']);assert sha(path)==proof['output_sha256'];input_hashes[str(path.relative_to(ROOT))]=sha(path)
   assert obj['modality']==m.lower();models[m]={(r['dialogue_id'],r['utterance_index']):r for r in obj['rows']};assert len(models[m])==proof['n']
   for r in models[m].values():
    p=r['probabilities'];s=sorted(p,reverse=True);assert len(p)==len(obj['classes']) and abs(sum(p)-1)<1e-6;assert r['prediction']==max(range(len(p)),key=p.__getitem__);assert abs(s[0]-r['confidence'])<1e-7 and abs(s[0]-s[1]-r['top1_top2'])<1e-7
    ent=-sum(v*math.log(max(v,1e-30)) for v in p)/math.log(len(p));assert abs(ent-r['normalized_entropy'])<1e-6
  assert set(models['T'])==set(models['A'])==set(models['V'])
  allrows[ds]={}
  for key in sorted(models['T']):
   label=models['T'][key]['label'];assert all(models[m][key]['label']==label for m in 'TAV')
   allrows[ds][key]=dict(dialogue_id=key[0],utterance_index=key[1],label=label,label_name=obj['classes'][label],**{m:models[m][key] for m in 'TAV'})
  def take(bucket,minimum=0):
   selected=[r for r in buckets if r['dataset']==ds and r['bucket']==bucket and float(r['minimum_subset_probability_margin'])>=minimum and float(r['minimum_TAV_wrong_probability_margin'])>=minimum]
   rows=[allrows[ds][r['dialogue_id'],int(r['utterance_index'])] for r in selected]
   assert all(a['label_name']==b['label'] for a,b in zip(rows,selected));return rows
  choices={'all_test':list(allrows[ds].values())}
  if ds=='iemocap':
   choices.update(stable_TV=take('A_added_to_TV'),stable_AV=take('T_added_to_AV'));assert len(choices['stable_TV'])==35 and len(choices['stable_AV'])==31
  else:
   selected=take('T_added_to_AV',.05);assert len(selected)==54
   choices.update(high_margin_AV=selected,high_margin_AV_neutral=[r for r in selected if r['label_name']=='neutral'],high_margin_AV_nonneutral=[r for r in selected if r['label_name']!='neutral'])
  for name,rows in choices.items():
   group=f'{ds}/{name}';groups[group]={pair:compare(rows,*pair) for pair in ['TA','TV','AV']}
   for r in rows:
    case={k:r[k] for k in ['dialogue_id','utterance_index','label','label_name']};case.update(dataset=ds,group=name)
    for m in 'TAV':
     for k in ['prediction','available',*METRICS]:case[m+'_'+k]=r[m][k]
    cases.append(case)
 result=dict(state='verified',training=False,reference_seed=0,cohort_selection='Fixed M4 seed0/1/42 stable buckets; MELD requires both-sided true-class margin >=.05 in every M4 seed',ranking='Cross-model raw max probability / negative normalized entropy / top1-top2; no calibration or fitted threshold',denominator='Both physically available, distinct T/A predicted labels, exactly one equals ground truth; both-wrong conflicts excluded only from ranking rate and separately counted',interval='Wilson95 is descriptive utterance-level, not a dialogue-cluster or multi-seed significance test',input_sha256=input_hashes,groups=groups)
 (DEST/'conflict_confidence.json').write_text(json.dumps(result,indent=2)+'\n')
 with (DEST/'conflict_confidence_cases.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(cases[0]),lineterminator='\n');w.writeheader();w.writerows(cases)
 print(json.dumps({g:v['TA'] for g,v in groups.items()},indent=2))
if __name__=='__main__':main()
