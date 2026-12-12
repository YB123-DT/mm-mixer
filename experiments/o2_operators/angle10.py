"""Use after stage.py in a new directory with plan.json containing only rotation."""
from prepare import sha
from pathlib import Path
p=Path('code/dialogue_mixer/nonlinear_training.py')
s=p.read_text()
a='    if up_lr_multiplier == 1.:'
assert s.count(a)==1
s=s.replace(a,'''    assert up_lr_multiplier == 1.
    angles=[b.modality.angle for b in model.blocks]
    ids={id(p) for p in angles}
    other=[p for p in model.parameters() if id(p) not in ids]
    assert len(ids)==2 and sum(p.numel() for p in angles)==1536
    groups=[dict(params=other,lr=lr),dict(params=angles,lr=10*lr)]
    return (torch.optim.AdamW(groups,lr=lr,weight_decay=weight_decay),
            dict(multiplier=10,group_names=['base','angle'],initial_lrs=[lr,10*lr]))
'''.rstrip()+'\n'+a)
p.write_text(s[:s.index(a)])
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+angle10-'+sha(p)+'\n')
