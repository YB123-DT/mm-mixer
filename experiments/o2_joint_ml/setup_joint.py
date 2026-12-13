from prepare import base,sha
from pathlib import Path
import shutil
shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
root=Path('code/dialogue_mixer')
p=root/'model.py'
t=root/'train.py'
assert sha(p)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
assert sha(t)=='fb3452b170fc56bd01aa45ba7921d356848508445f9784b10dbf23aeb1ad73ef'
shutil.copyfile('joint.py',root/'joint.py')
p.write_text(p.read_text().replace('        return DialogueMMMixer(config)','''        import os
        from .joint import install
        return install(DialogueMMMixer(config),config,os.environ["JOINT"])'''))
s=t.read_text().replace('    model = build_model(config).to(device)','    model = build_model(config).to(device)\n    order_digest = hashlib.sha256()')
s=s.replace('        for batch in train_loader:', '        for batch in train_loader:\n            order_digest.update(json.dumps(batch["dialogue_ids"]).encode())')
s=s.replace('        history.append(row)', '        row["order_hash"]=order_digest.hexdigest()\n        history.append(row)')
t.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+joint-'+sha(p)+'-'+sha(t)+'-'+sha(Path('joint.py'))+'\n')
