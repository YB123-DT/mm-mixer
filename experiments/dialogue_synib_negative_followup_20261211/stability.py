"""Separate stable negative outcomes from stable subset attribution."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
SUBSETS=('TA','TV','AV','T','A','V')
BUCKETS=dict(V_added_to_TA='TA',A_added_to_TV='TV',T_added_to_AV='AV',AV_added_to_T='T')
def case_stability(correct_by_seed):
    assert len(correct_by_seed)==3
    general=[not c['TAV'] and any(c[k] for k in SUBSETS) for c in correct_by_seed]
    stable=[k for k in SUBSETS if all(not c['TAV'] and c[k] for c in correct_by_seed)]
    return dict(general_3of3=all(general),general_votes=sum(general),stable_subsets=stable,
                stable_buckets=[name for name,k in BUCKETS.items() if k in stable])

def analyze(source,dest):
 source=Path(source);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);report={};samples=[]
 for ds in ['iemocap','meld']:
  per_seed={}
  for seed in [0,1,42]:
   folder=source/'runs'/f'{ds}_seed{seed}';result=json.loads((folder/'result.json').read_text());raw=(folder/'samples.csv').read_bytes();assert hashlib.sha256(raw).hexdigest()==result['sample_csv_sha256']
   with (folder/'samples.csv').open(newline='') as f:per_seed[seed]={(r['dialogue_id'],int(r['utterance_index'])):r for r in csv.DictReader(f)}
  ids=set(per_seed[0]);assert ids==set(per_seed[1])==set(per_seed[42]);n=len(ids)
  counts=dict(n=n,general_3of3=0,same_subset_3of3=0,four_bucket_union_3of3=0,stable_buckets={name:0 for name in BUCKETS},stable_subsets={k:0 for k in SUBSETS},overlap_masks={},per_seed={})
  for seed in [0,1,42]:
   counts['per_seed'][str(seed)]=dict(general=sum(r['category']=='negative_transfer' for r in per_seed[seed].values()),buckets={name:sum(bool(int(r['correct_'+k])) and not bool(int(r['correct_TAV'])) for r in per_seed[seed].values()) for name,k in BUCKETS.items()})
  overlaps=Counter()
  for key in sorted(ids):
   rows=[per_seed[s][key] for s in [0,1,42]];assert len({r['label'] for r in rows})==1
   c=[{k:bool(int(r['correct_'+k])) for k in ('TAV',*SUBSETS)} for r in rows];stat=case_stability(c)
   counts['general_3of3']+=stat['general_3of3'];counts['same_subset_3of3']+=bool(stat['stable_subsets']);counts['four_bucket_union_3of3']+=bool(stat['stable_buckets'])
   for k in stat['stable_subsets']:counts['stable_subsets'][k]+=1
   for name in stat['stable_buckets']:counts['stable_buckets'][name]+=1
   if stat['general_3of3']:
    mask='|'.join(stat['stable_buckets']) or 'no_consistent_specified_bucket';overlaps[mask]+=1
    samples.append(dict(dataset=ds,dialogue_id=key[0],utterance_index=key[1],label=int(rows[0]['label']),label_name=rows[0]['label_name'],stable_subsets='|'.join(stat['stable_subsets']),stable_buckets='|'.join(stat['stable_buckets'])))
  counts['overlap_masks']=dict(overlaps);assert counts['four_bucket_union_3of3']<=counts['same_subset_3of3']<=counts['general_3of3'];report[ds]=counts
 (dest/'stable_negative.json').write_text(json.dumps(dict(scope='Fixed causal M4, whole-dialogue raw-input removal; four buckets overlap and indicate associations, not verified modality fault',datasets=report),indent=2)+'\n')
 with (dest/'stable_negative_cases.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
 return report
if __name__=='__main__':
 import sys
 print(json.dumps(analyze(sys.argv[1],sys.argv[2]),indent=2))
