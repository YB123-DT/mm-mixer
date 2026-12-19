from pathlib import Path
import json,csv,sys
base=Path('../O2_KDHigh_20261213/iemocap/T1_A1')
def read(path):return json.loads(path.read_text())
out=csv.writer(sys.stdout)
out.writerow(['mode','seed','peak_epoch','peak_wf1','delta_pp','at_reference_epoch'])
for mode in ['full','shuffle','single','cross','random']:
    for seed in [0,1,42]:
        ref=base/'runs'/f'iemocap_O2_seed{seed}'
        best=read(ref/'best_test_metrics.json')
        job=Path('../O2_Match1219_'+mode)/str(seed)
        if mode!='full':assert (job/'verified').exists()
        run=ref if mode=='full' else job/'runs'/ref.name
        v=read(run/'best_test_metrics.json')
        hist=read(run/'history.json')
        assert len(hist)==100 and max(h['weighted_f1'] for h in hist)==v['weighted_f1']
        cfg=read(run/'config.json')
        old=read(ref/'config.json')
        for key in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert cfg[key]==old[key]
        out.writerow([mode,seed,v['epoch'],100*v['weighted_f1'],100*(v['weighted_f1']-best['weighted_f1']),100*hist[best['epoch']-1]['weighted_f1']])
