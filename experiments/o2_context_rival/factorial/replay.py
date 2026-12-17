from pathlib import Path
import sys,os
here=Path.cwd()
os.chdir(here.parent/'O2_ContextRival_1217')
sys.argv=['audit.py','audit']
src=Path('audit_gpu.py').read_text().split('    torch.testing.assert_close(full[:,first]')[0]
src=src.replace('items=[]','items=[]; moved=[]').replace('items.append','moved.append(bool((idx!=torch.arange(t+1)).any())); items.append')
exec(src+'''    if split=="test": torch.testing.assert_close(shuffled.mean(0),torch.load(here.parent/'O2_HistFact_1217/shuffle_test.pt',weights_only=True))
    torch.save((shuffled.cpu(),torch.tensor(moved)),here/(split+'.pt'))
''')
