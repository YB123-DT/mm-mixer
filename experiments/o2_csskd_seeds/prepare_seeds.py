from pathlib import Path
import shutil
src=Path(__file__).resolve().parents[1]/'o2_csskd_ses05'
for file in ('setup.py','check.py'):
    shutil.copy(src/file,file)
shutil.copy(src.parent/'o2_csskd/distill.py','distill.py')
shutil.copy(src.parent/'o2_axes/prepare.py','prepare.py')
s=(src/'run.py').read_text()
a="    cfg=read(base/'runs'/ref/'config.json')"
assert s.count(a)==1
s=s.replace(a,'''    seed=int(ref.split('seed')[-1])
    assert seed in (43,44,45) and ref==f'iemocap_O2_seed{seed}'
    cfg=read(base/'runs/iemocap_O2_seed42/config.json')
    cfg['training']['seed']=seed''')
Path('run.py').write_text(s)
s=(src/'launch.py').read_text()
assert s.count('(0,1,42)')==1
Path('launch.py').write_text(s.replace('(0,1,42)','(43,44,45)'))
Path('plan.json').write_text('["pgm","baseline","kd"]\n')
