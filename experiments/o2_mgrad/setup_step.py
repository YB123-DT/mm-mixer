import stage
from pathlib import Path
from prepare import sha
import shutil
root=Path('code/dialogue_mixer')
shutil.copyfile('step.py',root/'step.py')
p=root/'train.py'
s=p.read_text()
s=s.replace('    from .surgery import paired_text','    from .step import apply_step\n    from .surgery import paired_text')
s=s.replace('records=intervene(parts,args.axis_mode)','records=intervene(parts,"audit")')
s=s.replace('diagnostics.append(record(counts,parts,records))','''measured=apply_step(parts,records)
            diagnostics.append(torch.cat([record(counts,parts,records),measured]))''')
assert s.count('measured=apply_step')==1
p.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+step-'+sha(p)+'-'+sha(root/'step.py')+'\n')
