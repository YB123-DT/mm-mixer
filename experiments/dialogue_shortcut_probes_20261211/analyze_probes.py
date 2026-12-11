"""Full-Test geometry, disagreement, utterance and paired-noise diagnostics."""
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DEST=ROOT/'results/dialogue_shortcut_probes_20261211'
NEAR={frozenset(p) for p in [('happiness','excited'),('anger','frustration'),('sadness','frustration'),('anger','disgust')]}
POS={'happiness','excited','joy'};NEG={'anger','frustration','sadness','disgust','fear'}
def category(y,z):
 if y==z:raise ValueError('correct predictions are not errors')
 if y!='neutral' and z=='neutral':return 'nonneutral_to_neutral'
 if frozenset([y,z]) in NEAR:return 'operational_near_pair'
 if (y in POS and z in NEG) or (y in NEG and z in POS):return 'opposite_valence'
 return 'other_unassigned'
def ece(probabilities,labels,bins=15):
 p=np.asarray(probabilities);y=np.asarray(labels);c=p.max(-1);correct=p.argmax(-1)==y;result=0.;table=[]
 for i in range(bins):
  mask=(c>=i/bins)&((c< (i+1)/bins) if i<bins-1 else (c<=1))
  if mask.any():
   gap=abs(float(correct[mask].mean()-c[mask].mean()));result+=mask.mean()*gap;table.append(dict(bin=i,n=int(mask.sum()),accuracy=float(correct[mask].mean()),confidence=float(c[mask].mean()),gap=gap))
 return dict(n=len(y),accuracy=float(correct.mean()),ece=result,nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean()),bins=table)
def error_audit(rows,classes):
 result={}
 for high in [False,True]:
  selected=[r for r in rows if r['prediction']!=r['label'] and (not high or max(r['probabilities'])>=.75)];counts=Counter(category(classes[r['label']],classes[r['prediction']]) for r in selected);top2=sum(r['label'] in np.argsort(r['probabilities'])[-2:] for r in selected)
  result['overconfident_errors' if high else 'all_errors']=dict(n=len(selected),fraction_all_utterances=len(selected)/len(rows),category_counts={k:counts[k] for k in ['operational_near_pair','nonneutral_to_neutral','opposite_valence','other_unassigned']},category_fractions={k:counts[k]/len(selected) if selected else None for k in ['operational_near_pair','nonneutral_to_neutral','opposite_valence','other_unassigned']},true_top2_n=int(top2),true_top2_rate=top2/len(selected) if selected else None,confusion_pairs=dict(Counter(classes[r['label']]+' -> '+classes[r['prediction']] for r in selected).most_common()),near_pair_true_top2_n=sum(r['label'] in np.argsort(r['probabilities'])[-2:] for r in selected if category(classes[r['label']],classes[r['prediction']])=='operational_near_pair'))
 return result
def noise_summary(rows):
 outputs=[]
 for sigma in [.05,.1,.2]:
  selected=[r for r in rows if r['available'] and r['confidence']>=.75 and r['sigma']==sigma];groups={name:[r for r in selected if r['correct']==correct] for name,correct in [('high_correct',True),('high_wrong',False)]};summary={}
  for name,values in groups.items():summary[name]=dict(n=len(values),mean_confidence=float(np.mean([r['confidence'] for r in values])) if values else None,**{metric:float(np.mean([r[metric] for r in values])) if values else None for metric in ['flip_rate','original_top_probability_drop','true_probability_drop']})
  bins=[]
  for lo,hi in zip([.75,.8,.85,.9,.95],[.8,.85,.9,.95,1.000001]):
   a=[r for r in groups['high_correct'] if lo<=r['confidence']<hi];b=[r for r in groups['high_wrong'] if lo<=r['confidence']<hi];weight=min(len(a),len(b));bins.append(dict(low=lo,high=min(hi,1.),correct_n=len(a),wrong_n=len(b),common_weight=weight,correct_flip=float(np.mean([r['flip_rate'] for r in a])) if a else None,wrong_flip=float(np.mean([r['flip_rate'] for r in b])) if b else None,correct_probability_drop=float(np.mean([r['original_top_probability_drop'] for r in a])) if a else None,wrong_probability_drop=float(np.mean([r['original_top_probability_drop'] for r in b])) if b else None))
  w=sum(b['common_weight'] for b in bins);matched=sum(b['common_weight']*(b['wrong_flip']-b['correct_flip']) for b in bins if b['common_weight'])/w if w else None
  matched_drop=sum(b['common_weight']*(b['wrong_probability_drop']-b['correct_probability_drop']) for b in bins if b['common_weight'])/w if w else None
  # Cluster resample whole dialogues; each sample's ten-noise average is fixed.
  ids=sorted({r['dialogue_id'] for r in selected});stats=np.zeros((len(ids),6));index={d:i for i,d in enumerate(ids)}
  for r in selected:
   i=index[r['dialogue_id']];offset=0 if r['correct'] else 2;stats[i,offset]+=r['flip_rate'];stats[i,offset+1]+=1;stats[i,4 if r['correct'] else 5]+=r['original_top_probability_drop']
  rng=np.random.default_rng(8128);draw=stats[rng.integers(0,len(ids),size=(5000,len(ids)))].sum(1);valid=(draw[:,1]>0)&(draw[:,3]>0);delta=draw[valid,2]/draw[valid,3]-draw[valid,0]/draw[valid,1]
  drop_delta=draw[valid,5]/draw[valid,3]-draw[valid,4]/draw[valid,1]
  targets=[not r['correct'] for r in selected];aucs={name:float(roc_auc_score(targets,scores)) if len(set(targets))==2 else None for name,scores in [('probability_drop',[r['original_top_probability_drop'] for r in selected]),('one_minus_clean_confidence',[1-r['confidence'] for r in selected]),('flip_rate',[r['flip_rate'] for r in selected])]}
  raw=summary['high_wrong']['flip_rate']-summary['high_correct']['flip_rate'] if all(g['n'] for g in summary.values()) else None
  outputs.append(dict(sigma=sigma,groups=summary,flip_delta_wrong_minus_correct=raw,dialogue_bootstrap95=np.quantile(delta,[.025,.975]).tolist() if len(delta) else None,dialogue_bootstrap_bonferroni12=np.quantile(delta,[.05/24,1-.05/24]).tolist() if len(delta) else None,matched_confidence_flip_delta_wrong_minus_correct=matched,confidence_matching_bins=bins,matched_common_n=w,matched_confidence_probability_drop_delta=matched_drop,probability_drop_delta_dialogue_bootstrap95=np.quantile(drop_delta,[.025,.975]).tolist() if len(drop_delta) else None,error_detection_auroc=aucs))
 return outputs
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--metadata',default='/tmp/mm_shortcut_metadata.json');args=parser.parse_args();meta=json.loads(Path(args.metadata).read_text());audit=json.loads((DEST/'frozen/audit.json').read_text());assert audit['state']=='verified';cache={};errors={};calibration={};arbitration={};noise={};examples=[]
 for ds in ['iemocap','meld']:
  for model in ['T','A','M4']:
   path=DEST/'frozen'/f'{ds}_{model}_test.json';obj=json.loads(path.read_text());proof=next(x for x in audit['runs'] if x['name']==f'{ds}_{model}_test');assert hashlib.sha256(path.read_bytes()).hexdigest()==proof['output_sha256'];assert proof['exact_original_test_labels_predictions'];classes=obj['classes'];cache[ds,model]=obj
   rows=obj['rows'];assert all(r['prediction']==int(np.argmax(r['probabilities'])) for r in rows);errors[ds+'_'+model]=error_audit(rows,classes);calibration[ds+'_'+model]=ece([r['probabilities'] for r in rows],[r['label'] for r in rows])
   if model in ['T','A']:
    raw=json.loads((DEST/'frozen'/f'{ds}_{model}_test_noise.json').read_text());assert len(raw['rows'])==len(rows)*3 and raw['replicates']==10;noise[ds+'_'+model]=noise_summary(raw['rows'])
  t,a,m=(cache[ds,k]['rows'] for k in ['T','A','M4']);assert all((x['dialogue_id'],x['utterance_index'],x['label'])==(y['dialogue_id'],y['utterance_index'],y['label'])==(z['dialogue_id'],z['utterance_index'],z['label']) for x,y,z in zip(t,a,m));indices=[i for i in range(len(t)) if t[i]['prediction']!=a[i]['prediction']];ys=[t[i]['label'] for i in indices];routes={}
  def entropy(r):return -sum(p*math.log(max(p,1e-30)) for p in r['probabilities'])/math.log(len(classes))
  for policy in ['always_T','always_A','M4','max_confidence','min_entropy']:
   selected=[]
   for i in indices:
    if policy=='always_T':r=t[i]
    elif policy=='always_A':r=a[i]
    elif policy=='M4':r=m[i]
    elif policy=='max_confidence':r=t[i] if max(t[i]['probabilities'])>=max(a[i]['probabilities']) else a[i]
    else:r=t[i] if entropy(t[i])<=entropy(a[i]) else a[i]
    selected.append(r['probabilities'])
   routes[policy]=ece(selected,ys)
  arbitration[ds]=dict(n=len(indices),both_wrong=sum(t[i]['prediction']!=t[i]['label'] and a[i]['prediction']!=a[i]['label'] for i in indices),policies=routes,temperature_calibration=dict(status='not_fitted',reason='Existing checkpoints used all optimization dialogues; no unseen Dev. Test never used to fit temperature.'))
  target='A' if ds=='iemocap' else 'T';source=cache[ds,target]['rows'];chosen=sorted([r for r in source if r['prediction']!=r['label'] and max(r['probabilities'])>=.75 and (ds!='meld' or classes[r['label']]!='neutral')],key=lambda r:(-max(r['probabilities']),r['dialogue_id'],r['utterance_index']))[:10];lookup={k:{(r['dialogue_id'],r['utterance_index']):r for r in cache[ds,k]['rows']} for k in ['T','A','M4']}
  for rank,r in enumerate(chosen,1):
   key=r['dialogue_id'],r['utterance_index'];text=meta[ds][key[0]]['utterances'][key[1]];examples.append(dict(dataset=ds,rank=rank,ranked_model=target,dialogue_id=key[0],utterance_index=key[1],original_text=text,true_label=classes[r['label']],models={k:dict(predicted_label=classes[lookup[k][key]['prediction']],confidence=max(lookup[k][key]['probabilities']),probabilities=dict(zip(classes,lookup[k][key]['probabilities']))) for k in ['T','A','M4']}))
 result=dict(state='verified',seed=0,confidence_threshold=.75,near_pair_definition=sorted(sorted(p) for p in NEAR),error_buckets_are_operational_not_validated_Russell_angles=True,geometry=errors,raw_calibration=calibration,all_disagreement_arbitration=arbitration,noise=noise)
 (DEST/'probe_results.json').write_text(json.dumps(result,indent=2)+'\n');(DEST/'utterance_audit_20.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2)+'\n')
 lines=['# 20条高置信错误的原始当前台词审计','', '按原错误模型最大概率降序，固定sample ID打破并列；只据当前台词不判定讽刺或虚假捷径。完整T/A/M4概率向量见同名JSON。','']
 for e in examples:
  text=e['original_text']
  try:text=text.encode('latin1').decode('cp1252')
  except (UnicodeEncodeError,UnicodeDecodeError):pass
  lines.extend([f"## {e['dataset']} #{e['rank']} — {e['dialogue_id']}:{e['utterance_index']}",'',f"> {text}",'',f"真标签：{e['true_label']}；"+'；'.join(f"{k}→{v['predicted_label']}（{v['confidence']:.4f}）" for k,v in e['models'].items()),''])
 (DEST/'utterance_audit_20.md').write_text('\n'.join(lines).rstrip()+'\n');print(json.dumps({k:v['overconfident_errors'] for k,v in errors.items()},indent=2))
if __name__=='__main__':main()
