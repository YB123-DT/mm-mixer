"""Read official held-out secondary annotations for post-hoc audit only."""
from pathlib import Path
import sys,json,numpy as np
base=Path('/data2/yb/multimodalERC')
sys.path.insert(0,str(base/'O2_KDViews_20261214'))
from experiments.o2_m3ed.run import load
root=Path('/data2/yb/datasets/M3ED/official')
cfg=json.loads((base/'O2_M3ED_20261213/f4/config.json').read_text())
rows=load(root,root/cfg['pickle'])['test']
data=json.loads((root/'annotation.json').read_text())
labels='Happy Neutral Sad Disgust Anger Fear Surprise'.split()
ann={k:d for movie in (root/'movie_list_test.txt').read_text().split() for k,d in data[movie].items()}
v=[]
for k,r in rows.items():
    turns=ann[k]['Dialog']
    assert len(turns)==len(r[-1])
    for y,t in zip(r[-1],turns.values()):
        a=t['EmoAnnotation']
        assert labels[int(y)]==a['final_main_emo']
        choices=[a['EmoAnnotator'+str(i)].split(',') for i in (1,2,3)]
        v.append([sum(c in x for x in choices) for c in labels])
ref=np.load(base/'O2_Diagnostic_1218/f4.npz')
np.testing.assert_array_equal(ref['y'],np.concatenate([r[-1] for r in rows.values()]))
np.testing.assert_array_equal(ref['lengths'],[len(r[-1]) for r in rows.values()])
np.save('private_votes.npy',v)
