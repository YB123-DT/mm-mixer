"""Paired resampling of whole test dialogues, with the three seeds held fixed."""
from pathlib import Path
import csv
import numpy as np
import kd


def score(cm):
    support=cm.sum(-1)
    denom=support+cm.sum(-2)
    f1=2*cm.diagonal(axis1=-2,axis2=-1)/np.maximum(denom,1)
    return 100*((f1*support).sum(-1)/support.sum(-1)).mean(-1)


def run(ds):
    root=Path('../O2_KDHigh_20261213',ds)
    cfg=kd.read(root/'base'/f'{ds}_O2_seed0/config.json')
    test=kd.loader(cfg,'test')
    labels=[y[m].numpy() for batch in test for y,m in zip(batch['labels'],batch['umask'])]
    y=np.concatenate(labels)
    starts=np.cumsum([0]+[len(r) for r in labels[:-1]])
    c=len(cfg['classes'])
    assert len(starts)==len(cfg['test_dialogue_ids'])
    rng=np.random.default_rng(20261214)
    weights=rng.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=3000)
    scores={}
    for mode in ('K1','K2','K3','K4','K5'):
        matrices=[]
        for s in kd.SEEDS:
            d={'K1':root/'T1_A1/runs','K2':Path('../O2_KDUniform_20261214',ds,'runs')}.get(mode,Path(f'{ds}_{mode}_{s}/runs'))
            pred=kd.read(d/f'{ds}_O2_seed{s}/best_test_predictions.json')
            assert np.array_equal(y,pred['labels'])
            pairs=c*y+np.array(pred['predictions'])
            mat=np.add.reduceat(np.eye(c*c)[pairs],starts,axis=0)
            matrices.append(mat)
        cm=np.stack(matrices,axis=1).reshape(len(labels),-1)
        scores[mode]=score((weights@cm).reshape(-1,3,c,c))
    for a,b in [('K3','K1'),('K3','K2'),('K4','K5'),('K4','K1')]:
        low,high=np.percentile(scores[a]-scores[b],[2.5,97.5])
        yield [ds,a,b,len(labels),low,high]


if __name__=='__main__':
    with open('paired.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['dataset','a','b','dialogues','low','high'])
        for ds in ('iemocap','meld'):
            writer.writerows(run(ds))
