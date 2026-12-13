import setup_cv
from prepare import sha
from pathlib import Path
import shutil
root=Path('code/dialogue_mixer')
p=root/'model.py'
t=root/'train.py'
d=root/'distill.py'
shutil.copyfile('distill.py',d)
def patch(path,a,b):
    s=path.read_text()
    assert s.count(a)==1,a
    path.write_text(s.replace(a,b))
a='        model = DialogueMMMixer(config)'
patch(p,a,a+'''
        from .distill import attach
        attach(model,config,os.environ["KD_MODE"])''')
a='        total, count = 0.0, 0'
patch(t,a,a+'''
        from .distill import objective
        kd_weights=[]''')
a='                losses = dialogue_loss(output, batch["labels"], args.auxiliary_weight, class_weights=class_weights)'
patch(t,a,'''                loss, w = objective(model, output, batch["labels"])
                losses={"loss":loss}
                kd_weights.append(w.detach().tolist())''')
a='        metrics = evaluate(model, test_loader, device)'
patch(t,a,a+'''
        if epoch==20:
            (destination/"fixed_predictions.json").write_text(json.dumps(metrics))''')
a='        history.append(row)'
patch(t,a,'''        row["kd_weights"]=kd_weights
'''+a)
a='    (destination / "config.json").write_text(json.dumps(payload, indent=2) + "\\n")'
patch(t,a,'''    payload["distillation"]=dict(mode=model.kd_mode,temperature=1,teacher_detach=False,
        class_weight=model.kd_mode=="weighted",pgm=model.kd_mode in ("pgm","weighted"),
        mask="umask",css_commit="131e72055f7eac16e36f5ec72874b55aa281b97f")
'''+a)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+kd-'+sha(p)+'-'+sha(t)+'-'+sha(d)+'\n')
