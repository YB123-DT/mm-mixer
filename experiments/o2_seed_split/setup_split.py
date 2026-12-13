from pathlib import Path
import shutil
from prepare import sha

src=Path('../MM_Mixer_O2KDTune_20261213')
shutil.copytree(src/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
p=Path('code/dialogue_mixer/train.py')
assert sha(p)=='0c93137dac1318e105c693a51bdd90b111d24c7d3e3221501487e11f61eb24af'
s=p.read_text()
def patch(key,addition):
    global s
    assert s.count(key)==1
    s=s.replace(key,key+'\n'+addition)
patch('    model = build_model(config).to(device)', '''    import copy
    # Recreate the exact CPU RNG state after initialization for a different shuffle stream.
    if args.order_seed != args.seed:
        torch.random.default_generator.manual_seed(args.order_seed)
        dummy = build_model(config)
        del dummy
    torch.cuda.manual_seed_all(args.dropout_seed)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema_peak = -1.
    order_digest = hashlib.sha256()''')
patch('        for batch in train_loader:', '''            order_digest.update(json.dumps(batch["dialogue_ids"]).encode())''')
patch('            optimizer.step()', '''            with torch.no_grad():
                for a,b in zip(ema.parameters(),model.parameters()):
                    a.lerp_(b,1-args.ema_decay)''')
patch('        metrics = evaluate(model, test_loader, device)', '''        with torch.random.fork_rng(devices=[0]):
            smoothed = evaluate(ema, test_loader, device)
        if smoothed["weighted_f1"] > ema_peak:
            ema_peak = smoothed["weighted_f1"]
            torch.save(ema.state_dict(),destination/"ema.pt")
            (destination/"ema_predictions.json").write_text(json.dumps(smoothed))''')
patch('        row = {"epoch": epoch, "train_loss": total / count, **compact}', '''        row.update(ema=smoothed["weighted_f1"],order_hash=order_digest.hexdigest())''')
p.write_text(s)
Path('source_commit.txt').write_text((src/'source_commit.txt').read_text().strip()+'+split-'+sha(p)+'\n')
