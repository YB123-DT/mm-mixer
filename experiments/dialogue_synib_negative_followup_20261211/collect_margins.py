"""Recompute stable bucket margin sensitivity from the exported M4 CSVs."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from stability import BUCKETS
ROOT=Path(__file__).resolve().parents[2]
def main():
 root=ROOT/'results/dialogue_synib_negative_followup_20261211';reports={};cases=[]
 for ds in ['iemocap','meld']:
  rows={}
  for seed in [0,1,42]:
   folder=root/'margins/runs'/f'{ds}_seed{seed}';result=json.loads((folder/'result.json').read_text())
   assert result['state']=='verified' and result['original_tav_predictions_exact'] and result['parameters_unchanged']
   assert hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()==result['sample_csv_sha256']
   with (folder/'samples.csv').open(newline='') as f:rows[seed]={(r['dialogue_id'],int(r['utterance_index'])):r for r in csv.DictReader(f)}
   with (ROOT/'results/dialogue_synib_phase1_20261211/runs'/f'{ds}_seed{seed}'/'samples.csv').open(newline='') as f:
    for r in csv.DictReader(f):
     actual=rows[seed][(r['dialogue_id'],int(r['utterance_index']))];assert all(r['pred_'+k]==actual['pred_'+k] for k in ['TAV','TA','TV','AV','T','A','V'])
  reports[ds]={}
  for name,subset in BUCKETS.items():
   robust={str(t):0 for t in [0,.02,.05,.1]};labels=Counter();n=0
   for key in rows[0]:
    rs=[rows[seed][key] for seed in [0,1,42]]
    if not all(int(r['correct_'+subset]) and not int(r['correct_TAV']) for r in rs):continue
    n+=1;labels[rs[0]['label_name']]+=1;left=min(float(r['margin_'+subset]) for r in rs);right=min(-float(r['margin_TAV']) for r in rs)
    for tau in [0,.02,.05,.1]:robust[str(tau)]+=left>=tau and right>=tau
    cases.append(dict(dataset=ds,bucket=name,dialogue_id=key[0],utterance_index=key[1],label=rs[0]['label_name'],minimum_subset_probability_margin=left,minimum_TAV_wrong_probability_margin=right))
   reports[ds][name]=dict(stable_count=n,robust_margin_counts=robust,labels=dict(labels))
 (root/'margin_sensitivity.json').write_text(json.dumps(dict(state='verified',thresholds=[0,.02,.05,.1],scope='Minimum true-vs-best-other probability margin across all three seeds; not calibrated confidence or causal attribution',datasets=reports),indent=2)+'\n')
 with (root/'stable_bucket_margins.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
 print('Stable probability-margin sensitivity verified')
if __name__=='__main__':main()
