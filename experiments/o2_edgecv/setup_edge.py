import setup_cv
from pathlib import Path
from prepare import sha
import shutil
root=Path('code/dialogue_mixer')
shutil.copyfile('agreement.py',root/'agreement.py')
p=root/'train.py'
s=p.read_text()
def patch(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
patch('    best, best_metrics, history =','''    from .agreement import agreement, apply
    assert args.axis_mode=="agree" and not args.class_weight and not rdrop_alpha
    assert not config.use_auxiliary_supervision and config.block_order=="O2"
    best, best_metrics, history =''')
patch('        total, count = 0.0, 0','        audit=[]\n        total, count = 0.0, 0')
patch('            losses["loss"].backward()', '''            params,grads=agreement(model,batch,output)
            losses["loss"].backward()
            audit.append(apply(params,grads))''')
patch('        history.append(row)','        row["edge_mask"]=audit\n        history.append(row)')
p.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+edge-'+sha(p)+'-'+sha(root/'agreement.py')+'\n')
