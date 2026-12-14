"""Paired analysis of fixed students and final CE models under modality removal."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path('../O2_KDMean_20261214')


def tv(d):
    return np.abs(d).sum(-1) / 2


def audit(t, s, y, j):
    a, b = t.argmax(-1), s.argmax(-1)
    same = a[0] == b[0]
    close = same & (tv(t[0]-s[0]) <= .05)
    both = same & (a[0] == y)
    changed = a[j] != b[j]
    rescue = (a[0] == y) & (a[j] != y)
    retained = rescue & (b[0] == y) & (b[j] != y)
    independent = rescue & (b[0] == y) & (b[j] == y)
    missed = rescue & (b[0] != y)
    assert np.array_equal(retained | independent | missed, rescue)
    dt, ds = t[0]-t[j], s[0]-s[j]
    err = tv(dt-ds)
    rows = np.arange(len(y))
    return dict(n=len(y), wf1=100*f1_score(y,b[0],average='weighted'),
                same=same.sum(), full_tv=tv(t[0]-s[0]).mean(),
                masked_disagree=(changed & same).sum(), close=close.sum(),
                close_disagree=(changed & close).sum(),both=both.sum(),
                both_disagree=(changed & both).sum(),
                response_error=err.mean(), close_error=err[close].mean(),
                true_response_corr=np.corrcoef(dt[rows,y],ds[rows,y])[0,1],
                rescue=rescue.sum(), retained=retained.sum(),
                still_correct=independent.sum(), missed=missed.sum(),
                deleted_right_full_wrong=(missed & (b[j]==y)).sum()),err


def run():
    records, contrasts = [], []
    for name in ('iemocap','meld','f1','f4'):
        with np.load(ROOT/f'{name}_100.npz') as bank:
            ce, y, g = bank['p'], bank['y'], bank['group']
        counts = np.bincount(g)
        samples = np.random.default_rng(2025).multinomial(
            len(counts), np.ones(len(counts))/len(counts), size=2000)
        for stage in (10,20,40,60,100):
            with np.load(ROOT/f'{name}_{stage}.npz') as bank, np.load(f'{name}_{stage}.npz') as study:
                teachers, students = bank['p'], study['p']
                for data in (bank,study):
                    np.testing.assert_array_equal(data['group'],g)
                    np.testing.assert_array_equal(data['y'],y)
            for ref in ('full','exclude_seed'):
                for j,modality in enumerate('ATV',1):
                    key = dict(dataset=name,pct=stage,reference=ref,removed=modality)
                    diffs = []
                    for i,seed in enumerate((0,1,42)):
                        t = (teachers if ref=='full' else np.delete(teachers,i,axis=0)).mean(0)
                        errors = []
                        agree = t[0].argmax(1)
                        common = np.logical_and.reduce([
                            (v[0].argmax(1)==agree) & (tv(v[0]-t[0])<=.05)
                            for v in (ce[i],students[i])])
                        for label,s in [('CE',ce[i]),('KD',students[i])]:
                            stats, err = audit(t,s,y,j)
                            stats.update(common=common.sum(), common_error_sum=err[common].sum(),
                                         common_disagree=(common & (t[j].argmax(1)!=s[j].argmax(1))).sum(),
                                         teacher_wrong=(agree!=y).sum(),
                                         correct_on_wrong=((agree!=y)&(s[0].argmax(1)==y)).sum(),
                                         wrong_on_correct=((agree==y)&(s[0].argmax(1)!=y)).sum())
                            records.append(dict(**key,seed=seed,model=label,**stats))
                            errors.append(err)
                        diffs.append(errors[0]-errors[1])
                    delta = np.mean(diffs,0)
                    boot = (samples@np.bincount(g,weights=delta))/(samples@counts)
                    lo,hi = np.quantile(boot,[.025,.975])
                    contrasts.append(dict(**key,ce_minus_kd=delta.mean(),lo=lo,hi=hi,
                                          improved_seeds=sum(d.mean()>0 for d in diffs)))
    for path,rows in [('student.csv',records),('paired.csv',contrasts)]:
        with open(path,'x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    run()
