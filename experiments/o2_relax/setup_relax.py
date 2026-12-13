import shutil
from pathlib import Path
from prepare import sha
src=Path('../MM_Mixer_O2Spectral_20261213')
assert sha(src/'spectral.py')==sha(Path('strict.py'))
shutil.copytree(src/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
root=Path('code/dialogue_mixer')
assert sha(root/'spectral.py')==sha(Path('strict.py'))
shutil.copyfile('strict.py',root/'strict.py')
shutil.copyfile('relaxed.py',root/'spectral.py')
Path('source_commit.txt').write_text((src/'source_commit.txt').read_text().strip()+'+relax-'+sha(Path('relaxed.py'))+'\n')
