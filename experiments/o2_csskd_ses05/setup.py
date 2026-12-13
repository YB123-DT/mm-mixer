from prepare import base,sha
from pathlib import Path
import shutil
src=Path('../MM_Mixer_O2CSSKD_20261213')
assert sha(Path('distill.py'))==sha(src/'distill.py')
shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
root=Path('code/dialogue_mixer')
p=root/'model.py'
t=root/'train.py'
assert sha(p)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
assert sha(t)=='fb3452b170fc56bd01aa45ba7921d356848508445f9784b10dbf23aeb1ad73ef'
shutil.copyfile('distill.py',root/'distill.py')
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
s=p.read_text()
replace('        return DialogueMMMixer(config)','''        import os
        model=DialogueMMMixer(config)
        if os.environ["KD_MODE"]!="baseline":
            from .distill import attach
            attach(model,config,os.environ["KD_MODE"])
        return model''')
p.write_text(s)
s=t.read_text()
a='                losses = dialogue_loss(output, batch["labels"], args.auxiliary_weight, class_weights=class_weights)'
replace(a,'''                if hasattr(model,"students"):
                    from .distill import objective
                    loss,w=objective(model,output,batch["labels"])
                    losses={"loss":loss}
                    weights.append(w.detach().tolist())
                else:
    '''+a)
a='        total, count = 0.0, 0'
replace(a,a+'\n        weights=[]')
replace('        history.append(row)','''        if weights:
            row["kd_weights"]=weights
        history.append(row)''')
a='    (destination / "config.json").write_text(json.dumps(payload, indent=2) + "\\n")'
replace(a,'''    mode=getattr(model,"kd_mode","baseline")
    payload["distillation"]=dict(mode=mode,temperature=1,teacher_detach=False,
        class_weight=mode=="weighted",pgm=mode in ("pgm","weighted"),mask="umask")
'''+a)
t.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+ses05-'+sha(p)+'-'+sha(t)+'-'+sha(Path('distill.py'))+'\n')
