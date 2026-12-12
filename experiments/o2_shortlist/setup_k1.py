from pathlib import Path
from prepare import sha
import stage
p=Path('code/dialogue_mixer/model.py')
old='setup_transport(block.modality,os.environ["AXIS_MODE"])'
s=p.read_text()
assert s.count(old)==1
p.write_text(s.replace(old,'''mode = os.environ["AXIS_MODE"]
                assert mode in ("baseline", "k1")
                setup_transport(block.modality,"kron" if mode=="k1" and block is model.blocks[0] else "baseline")'''))
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+k1-'+sha(p)+'\n')
test=Path('check.py').read_text()
assert test.count('2*(768 if mode==')==1
Path('check_k1.py').write_text(test.replace("2*(768 if mode=='rotation' else 4102)","4102"))
