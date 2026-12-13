from pathlib import Path
import shutil
from prepare import sha

src=Path('../MM_Mixer_O2KDTune_20261213')
shutil.copytree(src/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
p=Path('code/dialogue_mixer/train.py')
assert sha(p)=='0c93137dac1318e105c693a51bdd90b111d24c7d3e3221501487e11f61eb24af'
s=p.read_text()
shutil.copyfile('swap.py',p.with_name('swap.py'))
key='    model = build_model(config).to(device)'
assert s.count(key)==1
s=s.replace(key, """    from .swap import swap
    model = swap(build_model(config), config, args, build_model).to(device)
    order_digest = hashlib.sha256()""")
s=s.replace('        for batch in train_loader:', '        for batch in train_loader:\n            order_digest.update(json.dumps(batch["dialogue_ids"]).encode())')
s=s.replace('        history.append(row)', '        row["order_hash"]=order_digest.hexdigest()\n        history.append(row)')
p.write_text(s)
Path('source_commit.txt').write_text((src/'source_commit.txt').read_text().strip()+'+swap-'+sha(p)+'-'+sha(Path('swap.py'))+'\n')
