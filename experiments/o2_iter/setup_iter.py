"""Stage alongside o2_axes/{prepare,run,launch}.py on biggpu."""
from prepare import base,sha
from pathlib import Path
import shutil
shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
p=Path('code/dialogue_mixer/model.py')
assert sha(p)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
s=p.read_text()
a='        return DialogueMMMixer(config)'
b='        for index, block in enumerate(self.blocks):'
assert s.count(a)==s.count(b)==1
s=s.replace(a,'''        import os
        model = DialogueMMMixer(config)
        mode = os.environ['AXIS_MODE']
        assert config.layers == 2 and config.block_order == "O2" and config.causal
        model.restart = 0.
        if mode != 'baseline':
            assert mode in ('s1','s2','s3','s4','r2','r3','r4')
            model.blocks = nn.ModuleList([model.blocks[0]] * int(mode[1]))
            model.restart = 0.1 if mode.startswith('r') else 0.
        return model''').replace(b,'''        initial = hidden
        for index, block in enumerate(self.blocks):
            if index and self.restart:
                hidden = torch.lerp(hidden, initial, self.restart)''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+iter-'+sha(p)+'\n')
