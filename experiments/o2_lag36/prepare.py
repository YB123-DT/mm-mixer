"""Create isolated +36 code from the frozen O2 archive."""
from pathlib import Path
import hashlib
import json
import shutil

base = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    cfg = json.loads((base/'runs/iemocap_O2_seed0/config.json').read_text())
    for fn, h in cfg['source_sha256'].items():
        assert sha(base/'code/dialogue_mixer'/fn) == h
    shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
    path = Path('code/dialogue_mixer/model.py')
    old = path.read_text()
    start = old.index('class StaticModalityMixing')
    prefix, code = old[:start], old[start:]
    code = code.replace('        self.groups = config.static_groups','''        self.lag = nn.Parameter(torch.zeros(3, 6))
        self.register_buffer("offdiag", torch.where(~torch.eye(3, dtype=torch.bool).flatten())[0], persistent=False)
        self.groups = config.static_groups''',1)
    code = code.replace('            update = route @ self.value(x)','''            v = self.value(x)
            update = route @ v
            weights = self.lag.new_zeros(3, 9).index_copy(1, self.offdiag, self.lag).view(3, 3, 3)
            for k in range(1, min(4, v.size(1))):
                delayed = weights[k-1] @ v[:, :-k]
                update = update + F.pad(delayed, (0, 0, 0, 0, k, 0))''',1)
    path.write_text(prefix+code)
    assert 'delayed = weights' in code
    Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+lag36-'+sha(path)+'\n')
