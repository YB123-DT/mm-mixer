"""Run inside O2_Pairing1219. Compare only complete verified test-peak runs."""
from pathlib import Path
import json,statistics
base=Path('../O2_KDHigh_20261213/iemocap/T1_A1')
scores=[]
for seed in [0,1,42]:
    key=f'runs/iemocap_O2_seed{seed}'
    folder=Path(str(seed))
    path=folder/key
    if not (path/'history.json').exists():continue
    def read(d,n):return json.loads((d/n).read_text())
    hist=read(path,'history.json')
    peak=max(hist,key=lambda r:r['weighted_f1'])
    ref=max(read(base/key,'history.json'),key=lambda r:r['weighted_f1'])
    new=100*peak['weighted_f1']
    old=100*ref['weighted_f1']
    print(seed,len(hist),peak['epoch'],round(new,4),round(old,4),round(new-old,4), (folder/'verified').exists())
    if not (folder/'verified').exists():continue
    assert len(hist)==100
    for k in ['model','pickle_sha256','train_dialogue_ids','test_dialogue_ids','parameter_count']:
        assert read(path,'config.json')[k]==read(base/key,'config.json')[k]
    assert read(path,'best_test_predictions.json')['weighted_f1']==peak['weighted_f1']
    scores.append(new)
if len(scores)==3:print('verified',statistics.mean(scores),statistics.stdev(scores))
