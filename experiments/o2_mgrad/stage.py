import shutil
from pathlib import Path
from prepare import base,sha

shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
root=Path('code/dialogue_mixer')
p=root/'train.py'
assert sha(p)=='fb3452b170fc56bd01aa45ba7921d356848508445f9784b10dbf23aeb1ad73ef'
assert sha(root/'model.py')=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
shutil.copyfile('surgery.py',root/'surgery.py')
s=p.read_text()
def patch(a,b):
    global s
    assert s.count(a)==1
    s=s.replace(a,b)
patch('    best, best_metrics, history =','''    from .surgery import paired_text, split_grads, intervene, record
    assert not rdrop_alpha and not config.use_auxiliary_supervision and class_weights is None
    best, best_metrics, history =''')
patch('        total, count = 0.0, 0','        diagnostics=[]\n        total, count = 0.0, 0')
patch('                output = model(batch)','''                text = paired_text(model,batch)
                output = model(batch)
                counts,parts=split_grads(model,batch,output,text)''')
patch('            losses["loss"].backward()','''            losses["loss"].backward()
            records=intervene(parts,args.axis_mode)''')
patch('            optimizer.step()','''            optimizer.step()
            diagnostics.append(record(counts,parts,records))
            del records,parts''')
patch('        history.append(row)','''        matrix=torch.stack(diagnostics)
        assert torch.isfinite(matrix).all()
        with (destination/"diagnostics.jsonl").open("a") as f:
            f.write(json.dumps(dict(epoch=epoch,batches=matrix.tolist()))+"\\n")
        history.append(row)''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+mgrad-'+sha(p)+'-'+sha(root/'surgery.py')+'\n')
