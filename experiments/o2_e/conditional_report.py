"""Audit paired student peaks, validation-selected M3ED scores and target edits."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return json.loads(path.read_text())


def collect(ds, mode, seed):
    job = Path(f'{ds}_{mode}_{seed}')
    if mode!='mean':
        assert (job/'verified').exists()
    if ds in ('iemocap','meld'):
        baseline = Path('../O2_KDHigh_20261213')/ds/'T1_A1'
        sub = Path('runs',f'{ds}_O2_seed{seed}')
        folder = (baseline if mode=='mean' else job)/sub
        cfg = read(folder/'config.json')
        ref = read(baseline/sub/'config.json')
        for k in ('model','train_dialogue_ids','test_dialogue_ids','parameter_count','pickle_sha256'):
            assert cfg[k]==ref[k]
        args = cfg['training']
        for k in ('lr','epochs','weight_decay','batch_size','lr_scheduler','seed','kd_alpha'):
            assert args[k]==ref['training'][k]
        if mode!='mean':
            assert args['kd_meta']==read(job/f'{ds}.json')
            assert args['kd_meta']['source_cache']==ref['training']['kd_meta']['cache']
        hist = read(folder/'history.json')
        assert len(hist) == args['epochs'] == (100 if ds == 'iemocap' else 50)
        best = max(hist,key=lambda x:x['weighted_f1'])
        assert best['epoch']==read(folder/'best_test_metrics.json')['epoch']
        return [best['epoch'],100*best['weighted_f1'],100*best['accuracy'],'','']
    baseline = Path(f'../O2_M3ED_F4Peak_20261214/peak1.0_{seed}')
    folder = baseline if mode=='mean' else job
    cfg, ref = [read(x/'config.json') for x in (folder,baseline)]
    for k in ('seed','lr','epochs','wd','batch_size','kd_weight','temperature','target_sha256','sha256'):
        assert cfg[k]==ref[k]
    if mode!='mean':
        assert cfg['conditional']==read(job/'f4.json')
    r = read(folder/'verified.json')
    hist = read(folder/'metrics.json')['val']
    assert len(r['test_curve'])==len(hist)==50
    assert max(r['test_curve'])==r['wf1']==r['test_curve'][r['epoch']-1]
    assert r['val_epoch']==1+max(range(50),key=lambda i:hist[i]['wf1'])
    assert r['test_curve'][r['val_epoch']-1]==r['val_selected']
    return [r['epoch'],r['wf1'],r['acc'],r['val_epoch'],r['val_selected']]


if __name__ == "__main__":
    with open('conditional.csv','w') as f, open('edits.csv','w') as g:
        writer, edits = [csv.writer(h,lineterminator='\n') for h in (f,g)]
        writer.writerow(['dataset','mode','seed','peak_epoch','wf1','acc','val_epoch','val_selected','delta_peak'])
        fields = 'method n selected flips restored lost tv subset_tv mass match_mae'.split()
        edits.writerow(['dataset',*fields])
        for ds in ('iemocap','f4'):
            for mode in ('mean','all','gate','random'):
                rows = [collect(ds,mode,s) for s in (0,1,42)]
                if mode=='mean':
                    baseline = rows
                else:
                    meta = read(Path(f'{ds}_{mode}/{ds}.json'))
                    edits.writerow([ds,*[meta[k] for k in fields]])
                for s,row,ref in zip((0,1,42),rows,baseline):
                    writer.writerow([ds,mode,s,*row,row[1]-ref[1]])
                for j in ([1,4] if ds=='f4' else [1]):
                    scores = [r[j] for r in rows]
                    print(ds,mode,j,[round(x,3) for x in scores],round(mean(scores),4),round(stdev(scores),4))
