import stage
from prepare import sha
from pathlib import Path

root=Path('code/dialogue_mixer')
model=root/'model.py'
s=model.read_text()
a='                setup_transport(block.modality,os.environ["AXIS_MODE"])'
assert s.count(a)==1
model.write_text(s.replace(a,'''                mode=os.environ["AXIS_MODE"]
                setup_transport(block.modality,"baseline" if mode.startswith("base") else "rotation")
                if mode=="init32":
                    nn.init.normal_(block.modality.angle,std=math.radians(3.))'''))
train=root/'train.py'
assert sha(train)=='fb3452b170fc56bd01aa45ba7921d356848508445f9784b10dbf23aeb1ad73ef'
s=train.read_text()
a='    scheduler = make_lr_scheduler('
assert s.count(a)==1
s=s.replace(a,'''    if args.axis_mode=="fast32":
        angles=[b.modality.angle for b in model.blocks]
        ids={id(p) for p in angles}
        other=[p for p in model.parameters() if id(p) not in ids]
        groups=[dict(params=other,lr=args.lr),dict(params=angles,lr=10*args.lr)]
        optimizer=torch.optim.AdamW(groups,lr=args.lr,weight_decay=args.weight_decay)
        nonlinear_lr_policy=dict(multiplier=10,group_names=["base","angle"],initial_lrs=[args.lr,10*args.lr])
    initial=[b.modality.angle.detach().clone() for b in model.blocks if hasattr(b.modality,"angle")]
    scheduler = make_lr_scheduler(''')
a='        history.append(row)'
assert s.count(a)==1
s=s.replace(a,'''        row["steps"]=epoch*len(train_loader)
        if initial:
            # A fresh DataLoader iterator consumes the CPU RNG even without shuffle.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
                for block in model.blocks:
                    block.modality.variant="baseline"
                off=evaluate(model,test_loader,device)
                for block in model.blocks:
                    block.modality.variant="rotation"
                assert off["labels"]==metrics["labels"]
                y=np.array(metrics["labels"])
                p=np.array(metrics["predictions"])
                q=np.array(off["predictions"])
                angle=torch.stack([b.modality.angle for b in model.blocks])
                row.update(off_wf1=off["weighted_f1"],flips=int((p!=q).sum()),
                           fixes=int(((p==y)&(q!=y)).sum()),breaks=int(((p!=y)&(q==y)).sum()),
                           angle_deg=angle.abs().mean().rad2deg().item(),
                           drift_deg=(angle-torch.stack(initial)).abs().mean().rad2deg().item())
        history.append(row)''')
train.write_text(s)
p=Path('source_commit.txt')
p.write_text(p.read_text().strip()+'+training-'+sha(model)+'-'+sha(train)+'\n')
