from pathlib import Path
import shutil
from prepare import sha

src = Path('../MM_Mixer_O2KDTune_20261213')
shutil.copytree(src/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
p = Path('code/dialogue_mixer/model.py')
assert sha(p)=='5c9e0ace78070fd04248c489f569cb3206b5d6ce1d6a5dface6b7eec73d2119b'
shutil.copyfile('spectral.py',p.with_name('spectral.py'))
s = p.read_text()
key = '            route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed'
assert s.count(key)==1
s = s.replace(key,'''            matrix = self.mixer.weight if isinstance(self.mixer, nn.Linear) else self.mixer(x)
            route = matrix.expand(*value.shape[:2], 3, 3) * allowed''')
s = s.replace('        return model\n','''        from .spectral import install
        return install(model,config,os.environ["POLICY"])
''')
p.write_text(s)
t = p.with_name('train.py')
assert sha(t)=='0c93137dac1318e105c693a51bdd90b111d24c7d3e3221501487e11f61eb24af'
s = t.read_text().replace('    model = build_model(config).to(device)','    model = build_model(config).to(device)\n    order_digest = hashlib.sha256()')
s = s.replace('        for batch in train_loader:', '        for batch in train_loader:\n            order_digest.update(json.dumps(batch["dialogue_ids"]).encode())')
s = s.replace('        history.append(row)', '        row["order_hash"]=order_digest.hexdigest()\n        history.append(row)')
t.write_text(s)
Path('source_commit.txt').write_text((src/'source_commit.txt').read_text().strip()+'+spectral-'+sha(p)+'-'+sha(t)+'-'+sha(Path('spectral.py'))+'\n')
