"""Copy only verified predictions for private paired analysis."""
from pathlib import Path
import shutil
dest=Path('private')
dest.mkdir(exist_ok=True)
for f in Path('.').glob('*/*/*/verified'):
    ds,mode,seed,_=f.parts
    shutil.copyfile(f.parent/f'runs/{ds}_O2_seed{seed}/best_test_predictions.json',dest/f'{ds}_{mode}_{seed}.json')
