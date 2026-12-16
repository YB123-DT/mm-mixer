"""Reuse the internal teacher fitter with the original MELD train/dev partition."""
from pathlib import Path
import sys

src=Path('teacher.py').read_text()
assert sys.argv[1]=='meldB'
start=src.index('        train,val,hold=split(main)')
end=src.index('    else:\n        assert {k[:5]',start)
src=src[:start]+'''        train=main
        val=hold=[k for k in pool if k in dev]
        assert len(train)==1038 and not set(train)&dev
'''+src[end:]
src=src.replace('train+val+hold','train+hold').replace('internal_selection_wf1','official_dev_wf1')
exec(compile(src,'teacher.py','exec'))
