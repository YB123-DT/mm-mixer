"""Frozen audio representation linear probes with explicit label semantics."""
import argparse,csv,difflib,hashlib,json,os,sys,warnings
from pathlib import Path
from collections import defaultdict,Counter
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args();root=Path(args.root);frozen=root/'frozen';metadata=json.loads((frozen/'metadata.json').read_text());official={};align=[]
for split,offset in [('train',0),('dev',1039),('test',1153)]:
 path=Path('/data2/yb/multimodalERC/MELD/Dataset/Data')/(split+'_sent_emo.csv');source=list(csv.DictReader(path.open(encoding='utf-8-sig')));grouped=defaultdict(list)
 for r in source:grouped[int(r['Dialogue_ID'])].append(r)
 n=0;excluded=[];mapped_total=0
 for dia,rows in grouped.items():
  rows=sorted(rows,key=lambda r:int(r['Utterance_ID']));key=str(dia+offset)
  if key not in metadata['meld']:continue
  expected=metadata['meld'][key]['utterances'];original_labels=metadata['meld'][key]['labels'];mapped=set();matcher=difflib.SequenceMatcher(a=expected,b=[r['Utterance'] for r in rows],autojunk=False)
  for block in matcher.get_matching_blocks():
   for delta in range(block.size):
    i,j=block.a+delta,block.b+delta;r=rows[j]
    # Never infer roles for unaligned or conflicting source annotations.
    if r['Emotion']!=['neutral','surprise','fear','sadness','joy','disgust','anger'][original_labels[i]]:continue
    assert r['Utterance']==expected[i];official[key,i]=r['Speaker'];mapped.add(i);n+=1
  mapped_total+=len(expected)
  if len(mapped)!=len(expected):excluded.append(dict(dialogue=key,n=len(expected),verified=len(mapped),unverified_positions=sorted(set(range(len(expected)))-mapped)))
 align.append(dict(split=split,offset=offset,rows_verified=n,original_css_rows=mapped_total,unverified_css_rows=mapped_total-n,unverified_dialogues=excluded,csv=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),alignment='Within fixed dialogue, monotonic exact text + emotion match; unmatched rows excluded, never role-filled by position'))

def metrics(y,pred,fitlabels):
 seen=np.isin(y,fitlabels);classes=np.unique(y);recalls=[float((pred[y==c]==c).mean()) for c in classes]
 return dict(n=len(y),accuracy=float((y==pred).mean()),macro_recall=float(np.mean(recalls)),seen_class_n=int(seen.sum()),seen_class_coverage=float(seen.mean()),seen_class_accuracy=float((y[seen]==pred[seen]).mean()) if seen.any() else None)
results=[]
for ds in ['iemocap','meld']:
 train=np.load(frozen/f'{ds}_A_train_features.npz');test=np.load(frozen/f'{ds}_A_test_features.npz');train_rows=json.loads((frozen/f'{ds}_A_train.json').read_text())['rows'];test_rows=json.loads((frozen/f'{ds}_A_test.json').read_text())['rows'];assert len(train_rows)==len(train['hidden']) and len(test_rows)==len(test['hidden'])
 ids=sorted(set(train['dialogue_ids'].tolist()));rng=np.random.default_rng(20251211);ids=np.array(ids)[rng.permutation(len(ids))];fit_ids=set(ids[:int(len(ids)*.8)]);fit=np.array([v in fit_ids for v in train['dialogue_ids']]);hold=~fit;assert fit.any() and hold.any() and not set(train['dialogue_ids'][fit])&set(train['dialogue_ids'][hold])
 def labels(rows,target):
  if target=='local_slot':return np.array([str(r['speaker_slot']) for r in rows])
  if target=='gender':return np.array(['M' if r['speaker_slot']==0 else 'F' for r in rows])
  if target=='actor_session_gender':return np.array([r['dialogue_id'][:5]+'_'+('M' if r['speaker_slot']==0 else 'F') for r in rows])
  return np.array([official.get((r['dialogue_id'],r['utterance_index']),'__UNVERIFIED__') for r in rows])
 targets=['gender','actor_session_gender'] if ds=='iemocap' else ['local_slot','official_character']
 for target in targets:
  y=labels(train_rows,target);ytall=labels(test_rows,target);fitmask=fit&(y!='__UNVERIFIED__');holdmask=hold&(y!='__UNVERIFIED__');testmask=ytall!='__UNVERIFIED__';yt=ytall[testmask];fitclasses=np.unique(y[fitmask]);majority=Counter(y[fitmask]).most_common(1)[0][0]
  for feature in ['raw','projection','hidden']:
   scaler=StandardScaler().fit(train[feature][fitmask]);xf=scaler.transform(train[feature][fitmask]);xh=scaler.transform(train[feature][holdmask]);xt=scaler.transform(test[feature][testmask]);head=RidgeClassifier(alpha=1.0).fit(xf,y[fitmask]);perm=np.random.default_rng(321).permutation(y[fitmask]);null=RidgeClassifier(alpha=1.0).fit(xf,perm)
   results.append(dict(dataset=ds,target=target,feature=feature,linear_head='StandardScaler(fit only) + RidgeClassifier(alpha=1); no tuning',fit_n=int(fitmask.sum()),fit_dialogues=len(fit_ids),holdout_dialogues=len(ids)-len(fit_ids),fit_classes=len(fitclasses),unverified_train_rows=int((y=='__UNVERIFIED__').sum()),unverified_test_rows=int((~testmask).sum()),backbone_saw_holdout_dialogues=True,holdout=metrics(y[holdmask],head.predict(xh),fitclasses),test=metrics(yt,head.predict(xt),fitclasses),majority_holdout=metrics(y[holdmask],np.full(holdmask.sum(),majority),fitclasses),majority_test=metrics(yt,np.full(len(yt),majority),fitclasses),permuted_holdout=metrics(y[holdmask],null.predict(xh),fitclasses),permuted_test=metrics(yt,null.predict(xt),fitclasses)))
 print(ds,'linear probes completed',flush=True)
(root/'speaker_probe.json').write_text(json.dumps(dict(state='verified',backbones_frozen=True,global_meld_mapping_alignment=align,results=results,caution='Identity decodability does not prove reliance or spuriousness. Final hidden states use speaker-conditioned temporal masks. IEMOCAP test actor identities are unseen; MELD slot is not global identity. Head-holdout dialogues were seen by the emotion backbone.'),indent=2)+'\n')
