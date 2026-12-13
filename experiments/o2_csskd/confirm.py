"""Run fixed epoch 20, preserving cosine horizon and epoch iterator RNG."""
from pathlib import Path
import shutil
from prepare import sha

root=Path('confirm')
root.mkdir()
shutil.copytree('code',root/'code',ignore=shutil.ignore_patterns('__pycache__'))
for file in ('prepare.py','checks.json'):
    shutil.copy(file,root/file)
import json
modes=json.loads(Path('advance.json').read_text())
assert modes and set(modes)<=set(json.loads(Path('plan.json').read_text()))
(root/'plan.json').write_text(json.dumps(modes)+'\n')
t=root/'code/dialogue_mixer/train.py'
s=t.read_text().replace('"dev", dialogue_ids=args.dev_ids','"test", dialogue_ids=args.test_ids').replace('"dev_dialogue_ids"','"test_dialogue_ids"')
s=s.replace('strict_peak_dev_wf1','fixed20')
a=s.index('        metrics = evaluate(model, test_loader, device)')
s=s[:a]+'''        if epoch<20:
            # Creating the validation iterator consumes one base seed, even in eval.
            iter(test_loader)
            scheduler.step()
            history.append(dict(epoch=epoch,train_loss=total/count,learning_rate=applied_lr,kd_weights=kd_weights))
            continue
        metrics = evaluate(model, test_loader, device)
        (destination/"fixed_predictions.json").write_text(json.dumps(metrics))
        compact = {k:v for k,v in metrics.items() if k not in {"labels","predictions"}}
        history.append(dict(epoch=epoch,train_loss=total/count,learning_rate=applied_lr,kd_weights=kd_weights,**compact))
        (destination/"history.json").write_text(json.dumps(history,indent=2)+"\\n")
        torch.save(model.state_dict(),destination/"fixed.pt")
        (destination/"status.json").write_text(json.dumps(dict(state="complete",epoch=20,**compact))+"\\n")
        return
'''
assert 'args.dev_ids' not in s
t.write_text(s)
(root/'source_commit.txt').write_text(Path('source_commit.txt').read_text().strip()+'+fixed-'+sha(t)+'\n')
s=Path('run.py').read_text()
s=s[:s.index("    args.selection=")]+'''    args.selection="fixed20"
    args.train_ids=cfg["train_dialogue_ids"]
    args.test_ids=cfg["test_dialogue_ids"]
    assert len(args.train_ids)==120 and len(args.test_ids)==31 and all(d.startswith("Ses05") for d in args.test_ids)
    assert sha(Path(args.pickle))==cfg["pickle_sha256"]
    assert args.causal
    c=MixerConfig(**cfg["model"])
    run_training(args,c)
    assert read(dest/"config.json")["parameter_count"]==read(Path("checks.json"))[mode]
    model=build_model(c).cuda().eval()
    model.load_state_dict(torch.load(dest/"fixed.pt",map_location="cpu"),strict=True)
    data=CSSDialogueDataset(args.pickle,args.dataset,"test",dialogue_ids=args.test_ids)
    loader=DataLoader(data,batch_size=args.batch_size,collate_fn=collate_dialogues)
    pred=evaluate(model,loader,torch.device("cuda"))
    assert pred==read(dest/"fixed_predictions.json") and len(pred["labels"])==1623
    (dest/"verify.json").write_text(json.dumps(dict(reloaded=True,sha=sha(dest/"fixed.pt"),n=1623,gpu=os.environ["CUDA_VISIBLE_DEVICES"]))+"\\n")
'''
(root/'run.py').write_text(s)
s=Path('launch.py').read_text().replace('(4,3,2,1)','(5,)').replace('12*len(plans)','3*len(plans)')
(root/'launch.py').write_text(s)
