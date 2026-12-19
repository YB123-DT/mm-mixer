"""Validate paired CE/KD protocols and collect per-seed WF1 percentage points."""
import csv,json,sys
from pathlib import Path

def read(path):
    return json.loads(path.read_text())

def peak(path):
    hist=read(path/'history.json')
    rec=read(path/'best_test_metrics.json')
    assert len(hist)==read(path/'config.json')['training']['epochs']
    assert rec['weighted_f1']==max(v['weighted_f1'] for v in hist)
    return rec['epoch'],100*rec['weighted_f1']

def protocol(path):
    cfg=read(path/'config.json')
    tr={k:v for k,v in cfg['training'].items() if k not in ('output','kd_alpha','axis_mode','axis_ablation','kd_meta')}
    return tr,[cfg[k] for k in ('model','selection','classes','pickle_sha256','train_dialogue_ids','test_dialogue_ids')]

writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['dataset','seed','axis','ce_epoch','ce','kd_epoch','kd','gain','full_gain_minus_gain'])
for ds in ('iemocap','meld'):
    arc=Path('../O2_KDHigh_20261213')/ds
    for seed in (0,1,42):
        key=f'{ds}_O2_seed{seed}'
        ref=arc/'T1_A1'/'runs'/key
        for axis in ('full','no_m','no_l','no_d','fixed_gate'):
            if axis=='full':
                ce,kd=arc/'base'/key,ref
            else:
                job=Path(f'{ds}_{axis}_{seed}')
                if not (job/'verified').exists():
                    if '--partial' in sys.argv:continue
                    raise RuntimeError(job)
                tag='LD' if axis in ('no_l','no_d') else ''
                ce=Path(f'../O2_Component{tag}_20261216/runs')/(axis+'-'+key)
                kd=job/'runs'/key
                assert read(ce/'config.json')['training']['axis_mode']==axis
                assert read(kd/'config.json')['training']['axis_ablation']==axis
            assert protocol(ce)==protocol(kd)==protocol(ref),(ds,seed,axis)
            tr=read(kd/'config.json')['training']
            assert tr['kd_alpha']==1 and tr['kd_meta']['cache']==read(arc/'T1_A1'/(ds+'.json'))['cache']
            a,c=peak(ce)
            b,k=peak(kd)
            if axis=='full':base=k-c
            writer.writerow([ds,seed,axis,a,c,b,k,k-c,base-(k-c)])
