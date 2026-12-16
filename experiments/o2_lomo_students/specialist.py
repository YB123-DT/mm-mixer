"""Complete missing full-training TA and AV teachers with the archived O2 trainer."""
from pathlib import Path
import sys

src=Path('../O2_ThreeViews_20261215/three.py').read_text()
sys.path.insert(0,str(Path('../O2_ThreeViews_20261215').resolve()))
ds,view,seed=sys.argv[1:]
assert view in ('ta','av') and seed in ('0','1')
src=src.replace("seed = 42 if role in ('check','teacher') else int(role)",f"seed = {seed}")
src=src.replace("==42",f"=={seed}").replace("f'{ds}_{view}_{role}'","f'{ds}_{view}_ce"+seed+"'")
# Export per-view predictions directly instead of the archived three-teacher replacement.
a=src.index('def targets(')
b=src.index('def main(',a)
src=src[:a]+'''def targets(ds, keys, labels, special, full_path, special_path):
    assert len(set(keys))==len(keys) and len(special)==len(torch.cat(labels))
    torch.testing.assert_close(special.sum(-1),torch.ones(len(special)))
    torch.save(dict(zip(keys,zip(special.split(list(map(len,labels))),labels))),'prob.pt')
    save('meta.json',dict(checkpoint=digest(special_path),cache=digest('prob.pt')))


'''+src[b:]
sys.argv=[sys.argv[0],ds,view,'teacher']
exec(compile(src,'three.py','exec'))
