"""Paired inference diagnostics on utterances with exactly one correct CE teacher."""
import sys
import json
import numpy as np
import torch
from .views import ROOT, SEEDS, inputs, digest, read


def analyze(logits,y):
    # [model, intervention, utterance, class]; interventions: full, -T, -A, -V
    correct = logits.argmax(-1)==y
    chosen = correct[:3,0].sum(0)==1
    ok = correct[:,:,chosen]
    winner = ok[:3,0].argmax(0)
    idx = np.arange(len(winner))
    z = logits[:,:,chosen,:]
    ensemble = torch.from_numpy(z[:3,0]).softmax(-1).mean(0).argmax(-1).numpy()==y[chosen]
    students = ok[3:,0]
    def retain(mask):
        return dict(n=int(mask.sum()),student_correct=students[:,mask].sum(1).tolist(),
                    by_student_votes=np.bincount(students[:,mask].sum(0),minlength=4).tolist())
    result = dict(seeds=SEEDS,total=retain(chosen[chosen]),ensemble_right=retain(ensemble),
                  ensemble_wrong=retain(~ensemble),winner_counts=np.bincount(winner,minlength=3).tolist())
    # For each utterance use the same competing class for all models and interventions.
    rival = z[:3,0].mean(0)
    rival[idx,y[chosen]] = -np.inf
    margins = z[:,:,idx,y[chosen]] - z[:,:,idx,rival.argmax(-1)]
    delta = margins[:3,:1] - margins[:3,1:]
    own = delta[winner,:,idx]
    peers = (delta.sum(0).T-own)/2
    gap = own-peers
    lost = ~ok[winner,1:,idx]
    result['modalities'] = {}
    for j,m in enumerate('TAV'):
        result['modalities'][m] = dict(winner_flips=retain(lost[:,j]),
            winner_only_flip_axis=retain(lost[:,j]&(lost.sum(1)==1)),
            winner_drop_mean=float(own[:,j].mean()),peer_drop_mean=float(peers[:,j].mean()),
            paired_gap_median=float(np.median(gap[:,j])),
            winner_larger_drop=int((gap[:,j]>0).sum()),
            per_seed_median=[float(np.median(gap[winner==s,j])) for s in range(3)])
    result['multiple_flips']=retain(lost.sum(1)>1)
    result['no_flips']=retain(~lost.any(1))
    return result


@torch.inference_mode()
def run(ds):
    ref = read(ROOT/'reference'/f'{ds}.json')
    bank=[]
    for model,data,_,path in inputs(ds):
        assert digest(path)==ref['checkpoints'][len(bank)]['sha256']
        labels = torch.cat([b['labels'][b['umask'].bool()] for b in data]).numpy()
        if bank:
            assert np.array_equal(labels,y)
        y=labels
        outputs=[]
        for m in ('','t','a','v'):
            rows=[]
            for b in data:
                batch=dict(b)
                if m:
                    batch[m]=torch.zeros_like(b[m])
                    batch.pop('physical_available',None)
                out=model(batch)
                z=out['logits'] if isinstance(out,dict) else out
                rows.append(z[b['umask'].bool()])
            outputs.append(torch.cat(rows).numpy())
        bank.append(np.stack(outputs))
    results=analyze(np.stack(bank),y)
    for k in ('n','student_correct'):
        assert results['total'][k]==ref['by_teacher_correct_count'][1][k]
    (ROOT/f'{ds}.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(ds,'verified')


if __name__=='__main__':
    run(sys.argv[1])
